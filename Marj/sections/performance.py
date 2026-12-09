"""Section 4: Model Performance & Feature Importance."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score, roc_curve

import config
from core import cached, modeling
from ui.components import interp, kpi, show_chart, show_df, warn


def _metrics(t):
    perf, cms, probas, baseline = modeling.evaluate_models(t)
    best = perf.iloc[0]
    st.markdown("## Model Performance & Feature Importance")

    c1, c2, c3, c4 = st.columns(4)
    with c1: kpi("Accuracy", f"{best['Accuracy'] * 100:.1f}%")
    with c2: kpi("Precision (macro)", f"{best['Precision (macro)'] * 100:.1f}%")
    with c3: kpi("Recall (macro)", f"{best['Recall (macro)'] * 100:.1f}%")
    with c4: kpi("F1 (macro)", f"{best['F1 (macro)'] * 100:.1f}%")
    interp(f"Best-performing algorithm on the test set is {best['Model']} with macro-F1 {best['F1 (macro)']:.4f}. "
           "Macro averaging weights every commodity class equally, which is the appropriate summary under class "
           "imbalance; weighted averages are also reported for comparability with the literature.")

    st.markdown("### Comparative Model Metrics — Macro and Weighted Averages")
    show_df(pd.concat([perf, pd.DataFrame([baseline])], ignore_index=True), hide_index=True)
    gain = best["Accuracy"] - baseline["Accuracy"]
    interp(f"The last row is the baseline: a classifier that always predicts the most common commodity. It reaches "
           f"{baseline['Accuracy'] * 100:.1f}% accuracy but only {baseline['F1 (macro)']:.4f} macro-F1. {best['Model']} is "
           f"{gain * 100:+.1f} percentage points in accuracy and {best['F1 (macro)'] - baseline['F1 (macro)']:+.4f} in "
           "macro-F1 relative to the baseline, so macro-F1 is the fairer measure of improvement.")

    st.markdown("### Confusion Matrix — Best Model")
    classes = list(t.le.classes_)
    cm = cms[best["Model"]]
    fig_cm = px.imshow(cm, text_auto=True, x=classes, y=classes, color_continuous_scale="Teal",
                       title=f"Confusion Matrix — {best['Model']}")
    fig_cm.update_layout(height=420, xaxis_title="Predicted", yaxis_title="Actual")
    show_chart(fig_cm)
    lc = modeling.largest_confusion(cm, classes)
    interp("Diagonal cells are correct predictions; off-diagonal cells are mistakes. " +
           (f"The most frequent mistake is actual {lc[0]} predicted as {lc[1]} ({lc[2]} parcels)." if lc
            else "There were no mistakes on the test set."))

    st.markdown("### ROC-AUC Curves — One-vs-Rest")
    fig_roc = go.Figure()
    for name, proba in probas.items():
        if proba is None:
            continue
        for i, cls in enumerate(classes):
            try:
                y_bin = (t.yte == i).astype(int)
                fpr, tpr, _ = roc_curve(y_bin, proba[:, i])
                auc_v = roc_auc_score(y_bin, proba[:, i])
                fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{name} — {cls} (AUC {auc_v:.2f})"))
            except Exception:
                continue
    fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="gray"), name="Chance"))
    fig_roc.update_layout(height=480, xaxis_title="False Positive Rate", yaxis_title="True Positive Rate",
                          title="ROC Curves — One-vs-Rest per Commodity Class")
    show_chart(fig_roc)
    interp("AUC above 0.80 indicates strong separability for that commodity class; curves close to the diagonal mark "
           "classes the model cannot distinguish and that would need additional predictors such as soil or climate variables.")
    return perf


def _importance(t):
    rf = t.models.get("Random Forest")
    if rf is None:
        return
    st.markdown("### Feature Importance — Random Forest")
    by_var = modeling.aggregate_by_variable(t.feat_names, rf.feature_importances_)
    fig_v = px.bar(by_var.sort_values("Importance"), x="Importance", y="Variable", orientation="h",
                   color="Importance", color_continuous_scale="Teal",
                   title="Importance by Original Variable (one-hot columns added back together)")
    fig_v.update_layout(height=380, showlegend=False, yaxis_title="")
    show_chart(fig_v)
    top = by_var.head(3)["Variable"].tolist()
    interp(f"The most influential variables are {top[0]}, then {top[1]} and {top[2]}. Barangay and municipality are split "
           "into many one-hot columns, so they are added back together here to be comparable with area and year.")

    imp = pd.DataFrame({"Feature": t.feat_names, "Importance": rf.feature_importances_}).sort_values(
        "Importance", ascending=False).head(15)
    fig_imp = px.bar(imp.sort_values("Importance"), x="Importance", y="Feature", orientation="h",
                     color="Importance", color_continuous_scale="Teal", title="Top 15 Individual Encoded Features")
    fig_imp.update_layout(height=450, showlegend=False, yaxis_title="")
    show_chart(fig_imp)

    st.markdown("### SHAP Explainability — Random Forest")
    try:
        import shap
        Xte_df = pd.DataFrame(t.Xte, columns=t.feat_names)
        sv = shap.TreeExplainer(rf).shap_values(Xte_df)
        if isinstance(sv, list):                      # older shap: one array per class
            mean_abs = np.mean([np.abs(a).mean(axis=0) for a in sv], axis=0)
        else:
            sv = np.asarray(sv)
            mean_abs = np.abs(sv).mean(axis=(0, 2)) if sv.ndim == 3 else np.abs(sv).mean(axis=0)
        shap_var = modeling.aggregate_by_variable(t.feat_names, mean_abs).rename(columns={"Importance": "Mean_Abs_SHAP"})
        fig_s = px.bar(shap_var.sort_values("Mean_Abs_SHAP"), x="Mean_Abs_SHAP", y="Variable", orientation="h",
                       color="Mean_Abs_SHAP", color_continuous_scale="Teal",
                       title="Mean Absolute SHAP Value by Original Variable")
        fig_s.update_layout(height=380, showlegend=False, yaxis_title="")
        show_chart(fig_s)
        same = shap_var.iloc[0]["Variable"] == by_var.iloc[0]["Variable"]
        interp(f"SHAP ranks {shap_var.iloc[0]['Variable']} first. "
               + ("This matches the top variable of the impurity-based importance, which supports the ranking."
                  if same else f"Impurity-based importance ranks {by_var.iloc[0]['Variable']} first, so the two methods "
                  "disagree on the top variable; SHAP is the more reliable of the two."))
    except Exception as e:
        warn(f"SHAP could not run in this environment ({e}). Install `shap` to enable it.")

    st.markdown("### LIME Local Explanation — First Test Record")
    try:
        import lime.lime_tabular as lime_tab
        explainer = lime_tab.LimeTabularExplainer(t.Xtr, feature_names=t.feat_names,
                                                  class_names=list(t.le.classes_), mode="classification")
        exp = explainer.explain_instance(t.Xte[0], rf.predict_proba, num_features=8)
        show_df(pd.DataFrame([{"Feature": f, "Weight": w} for f, w in exp.as_list()]), hide_index=True)
        interp("LIME reports the local feature weights for a single test record. They are specific to that parcel and "
               "complement the global view of SHAP.")
    except Exception as e:
        warn(f"LIME could not run in this environment ({e}). Install `lime` to enable it.")


def _clusters(t, df):
    st.markdown("### K-Means Clustering — Site Archetypes")
    if len(t.X_scaled) < 10 or len(t.le.classes_) < 2:
        return
    try:
        k = min(4, len(t.le.classes_))
        labels = KMeans(n_clusters=k, random_state=config.RANDOM_STATE, n_init=10).fit_predict(t.X_scaled)
        coords = PCA(n_components=2, random_state=config.RANDOM_STATE).fit_transform(t.X_scaled)
        cl = pd.DataFrame({"PC1": coords[:, 0], "PC2": coords[:, 1], "Cluster": labels.astype(str),
                           "Commodity": t.le.inverse_transform(t.y_enc),
                           "Species": df["SPECIES"].values, "Municipality": df["MUNI_CITY"].values,
                           "Barangay": df["BARANGAY"].values})
        fig = px.scatter(cl, x="PC1", y="PC2", color="Cluster", symbol="Commodity",
                         hover_data=["Municipality", "Barangay", "Commodity", "Species"],
                         title=f"K-Means Site Archetypes (k={k}, PCA-reduced)",
                         color_discrete_sequence=config.TEAL_PALETTE)
        fig.update_layout(height=480)
        show_chart(fig)
        show_df(cl.groupby("Cluster").agg(Parcels=("Commodity", "size")).reset_index(), hide_index=True)
        dom = cl["Cluster"].value_counts().index[0]
        sub = cl[cl["Cluster"] == dom]
        interp(f"K-Means split the site feature space into {k} archetypes. Cluster {dom} is the largest and is dominated "
               f"by {sub['Commodity'].mode().iloc[0]} (most common tree: {sub['Species'].mode().iloc[0]}), a site-profile "
               "group that CENRO can target with a standardized commodity package.")
    except Exception as e:
        warn(f"K-Means could not be computed: {e}")


def _correlation(df):
    st.markdown("### Correlation of Continuous Predictors")
    corr_df = df[config.NUM_FEATURES].dropna()
    if len(corr_df) > 2:
        corr = corr_df.corr()
        fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                        title="Pearson Correlation — YR_ESTAB vs AREA_HA")
        fig.update_layout(height=350)
        show_chart(fig)
        r = corr.iloc[0, 1]
        interp(f"Pearson r = {r:.3f} between establishment year and area, a {'positive' if r >= 0 else 'negative'} "
               "relationship: it shows how much later NGP parcels differ in size from earlier ones.")


def render(ctx):
    df = ctx.df
    with st.spinner("Evaluating models, computing ROC curves and SHAP values..."):
        t = cached.get_trained(df)
    _metrics(t)
    _importance(t)
    _clusters(t, df)
    _correlation(df)
