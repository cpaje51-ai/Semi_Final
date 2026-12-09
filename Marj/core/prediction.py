"""Turning a trained model into predictions and species recommendations. No Streamlit code here.

The model predicts the COMMODITY class (Timber, Agroforestry, ...). The specific tree
(Gmelina, Mahogany, ...) is then taken from the most-planted species of that commodity in
the same barangay, else the same municipality, else the whole CENRO. It is a frequency
lookup from past plantings, not a second machine learning model.
"""
import numpy as np
import pandas as pd

import config
from core.modeling import encode_features


# ----------------------------------------------------------- species lookup
def build_species_lookup(df):
    known = df[~df["SPECIES"].str.startswith("Unspecified")]

    def top(keys):
        if known.empty:
            return {}
        return known.groupby(keys)["SPECIES"].agg(lambda s: s.value_counts().index[0]).to_dict()

    return {
        "barangay": top(["MUNI_CITY", "BARANGAY", "COMMODITY"]),
        "municipality": top(["MUNI_CITY", "COMMODITY"]),
        "cenro": top(["COMMODITY"]),
    }


def recommend_species(muni, brgy, commodity, lookup):
    for level, key in (("barangay", (muni, brgy, commodity)),
                       ("municipality", (muni, commodity)),
                       ("cenro", commodity)):
        hit = lookup[level].get(key)
        if hit:
            return hit
    return f"No species recorded ({commodity})"


# ----------------------------------------------------------------- predicting
def _matrix(df_feat, trained):
    enc = encode_features(df_feat).reindex(columns=trained.feat_names, fill_value=0)
    return trained.scaler.transform(enc)


def predict_records(df_rows, df_all, trained, model_name):
    """Predictions for existing parcels. Returns (dataframe with new columns, probability matrix)."""
    model = trained.models[model_name]
    proba = model.predict_proba(_matrix(df_rows, trained))
    out = df_rows.copy()
    out["Predicted_Commodity"] = trained.le.inverse_transform(proba.argmax(axis=1))
    out["Prediction_Confidence"] = proba.max(axis=1)
    out["Prediction_Uncertainty"] = 1 - out["Prediction_Confidence"]
    lookup = build_species_lookup(df_all)
    out["Recommended_Species"] = [
        recommend_species(m, b, c, lookup)
        for m, b, c in zip(out["MUNI_CITY"], out["BARANGAY"], out["Predicted_Commodity"])
    ]
    return out, proba


def predict_new_site(site, df_all, trained, model_name):
    """`site` is a dict with the 7 feature values. Returns (commodity, species, probability Series)."""
    row = pd.DataFrame([site])
    proba = trained.models[model_name].predict_proba(_matrix(row, trained))[0]
    probs = pd.Series(proba, index=trained.le.classes_).sort_values(ascending=False)
    commodity = probs.index[0]
    species = recommend_species(site["MUNI_CITY"], site["BARANGAY"], commodity, build_species_lookup(df_all))
    return commodity, species, probs
