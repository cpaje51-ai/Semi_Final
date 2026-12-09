"""Training and evaluating the classifiers. No Streamlit code here.

To add or change an algorithm, edit `build_models()`. Nothing else needs to change.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, cross_val_score,
                                     train_test_split)
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

import config


@dataclass
class TrainedModels:
    models: dict
    feat_names: list
    le: LabelEncoder
    scaler: StandardScaler
    Xtr: np.ndarray
    Xte: np.ndarray
    ytr: np.ndarray
    yte: np.ndarray
    X_scaled: np.ndarray
    y_enc: np.ndarray
    cv_scores: dict
    skipped: dict = field(default_factory=dict)   # model name -> reason it was not trained


# ---------------------------------------------------------------- preparation
def encode_features(df_feat):
    return pd.get_dummies(df_feat[config.CAT_FEATURES + config.NUM_FEATURES],
                          columns=config.CAT_FEATURES, drop_first=False)


def n_folds(y_enc):
    """10 folds, or fewer if the rarest class has fewer than 10 records."""
    return max(2, min(config.CV_FOLDS, int(np.bincount(y_enc).min())))


def build_models():
    """Return ({name: unfitted model}, {name: reason skipped})."""
    models = {
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=config.RANDOM_STATE, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=150, random_state=config.RANDOM_STATE),
        "Support Vector Machine": SVC(kernel="rbf", probability=True, random_state=config.RANDOM_STATE),
    }
    skipped = {}
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(n_estimators=150, eval_metric="mlogloss",
                                          random_state=config.RANDOM_STATE)
    except Exception as e:                      # library missing or broken
        skipped["XGBoost"] = f"not available in this environment ({e})"
    return models, skipped


# -------------------------------------------------------------------- training
def train_models(df_train):
    X_enc = encode_features(df_train)
    le = LabelEncoder()
    y_enc = le.fit_transform(df_train["COMMODITY"])
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_enc)
    Xtr, Xte, ytr, yte = train_test_split(X_scaled, y_enc, test_size=config.TEST_SIZE,
                                          random_state=config.RANDOM_STATE, stratify=y_enc)
    models, skipped = build_models()
    for name, m in list(models.items()):
        try:
            m.fit(Xtr, ytr)
        except Exception as e:
            skipped[name] = f"training failed ({e})"
            del models[name]

    skf = StratifiedKFold(n_splits=n_folds(y_enc), shuffle=True, random_state=config.RANDOM_STATE)
    cv_scores = {}
    for name, m in models.items():
        try:
            cv_scores[name] = cross_val_score(m, X_scaled, y_enc, cv=skf, scoring="f1_macro", n_jobs=-1)
        except Exception:
            cv_scores[name] = np.array([np.nan])
    return TrainedModels(models, X_enc.columns.tolist(), le, scaler, Xtr, Xte, ytr, yte,
                         X_scaled, y_enc, cv_scores, skipped)


def grid_search_rf(df_train):
    X_scaled = StandardScaler().fit_transform(encode_features(df_train))
    y_enc = LabelEncoder().fit_transform(df_train["COMMODITY"])
    skf = StratifiedKFold(n_splits=n_folds(y_enc), shuffle=True, random_state=config.RANDOM_STATE)
    gs = GridSearchCV(RandomForestClassifier(random_state=config.RANDOM_STATE, n_jobs=-1),
                      config.RF_PARAM_GRID, cv=skf, scoring="f1_macro", n_jobs=-1)
    gs.fit(X_scaled, y_enc)
    return gs.best_params_, gs.best_score_


# ------------------------------------------------------------------ evaluation
def _scores(yte, yp):
    return {
        "Accuracy": accuracy_score(yte, yp),
        "Precision (macro)": precision_score(yte, yp, average="macro", zero_division=0),
        "Precision (weighted)": precision_score(yte, yp, average="weighted", zero_division=0),
        "Recall (macro)": recall_score(yte, yp, average="macro", zero_division=0),
        "Recall (weighted)": recall_score(yte, yp, average="weighted", zero_division=0),
        "F1 (macro)": f1_score(yte, yp, average="macro", zero_division=0),
        "F1 (weighted)": f1_score(yte, yp, average="weighted", zero_division=0),
    }


def evaluate_models(t):
    """Returns (perf table, confusion matrices, probabilities per model, baseline row).

    The baseline is a classifier that always predicts the most frequent commodity.
    """
    rows, cms, probas = [], {}, {}
    for name, m in t.models.items():
        yp = m.predict(t.Xte)
        rows.append({"Model": name, **_scores(t.yte, yp)})
        cms[name] = confusion_matrix(t.yte, yp)
        try:
            probas[name] = m.predict_proba(t.Xte)
        except Exception:
            probas[name] = None
    perf = pd.DataFrame(rows).sort_values("F1 (macro)", ascending=False).reset_index(drop=True)

    dummy = DummyClassifier(strategy="most_frequent").fit(t.Xtr, t.ytr)
    majority = t.le.classes_[int(dummy.classes_[0])]
    baseline = {"Model": f"Baseline (always '{majority}')", **_scores(t.yte, dummy.predict(t.Xte))}
    return perf, cms, probas, baseline


def pick_best(perf):
    return perf.iloc[0]["Model"]


# -------------------------------------------------------- feature importance
def variable_of(encoded_col):
    """'BARANGAY_Consuelo' -> 'BARANGAY'; numeric columns map to themselves."""
    for c in config.CAT_FEATURES:
        if encoded_col.startswith(c + "_"):
            return c
    return encoded_col


def aggregate_by_variable(feat_names, values):
    """Sum importance of one-hot columns back to the original variable."""
    s = pd.Series(np.asarray(values, dtype=float), index=[variable_of(f) for f in feat_names])
    return (s.groupby(level=0).sum().rename("Importance").rename_axis("Variable")
            .reset_index().sort_values("Importance", ascending=False))


def largest_confusion(cm, classes):
    """(actual, predicted, count) of the biggest off-diagonal cell, or None."""
    off = cm.copy().astype(float)
    np.fill_diagonal(off, 0)
    if off.max() <= 0:
        return None
    i, j = np.unravel_index(off.argmax(), off.shape)
    return classes[i], classes[j], int(cm[i, j])
