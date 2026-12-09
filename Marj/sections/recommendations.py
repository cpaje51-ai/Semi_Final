"""Section 5: Commodity Selection Recommendations (with the specific tree to plant)."""
import pandas as pd
import plotly.express as px
import streamlit as st

import config
from core import cached, modeling
from core.prediction import predict_new_site, predict_records
from ui.components import interp, show_chart, show_df, warn


def _new_site_form(ctx, t, best_name):
    df = ctx.df
    st.markdown("### Predict for a New Site")
    c1, c2, c3 = st.columns(3)
    with c1:
        muni = st.selectbox("Municipality", sorted(df["MUNI_CITY"].unique()), key="ns_muni")
        brgy = st.selectbox("Barangay", sorted(df.loc[df["MUNI_CITY"] == muni, "BARANGAY"].unique()), key="ns_brgy")
    with c2:
        tenure = st.selectbox("Tenure", sorted(df["TENURE"].unique()), key="ns_tenure")
        zone = st.selectbox("Zone", sorted(df["ZONE"].unique()), key="ns_zone")
    with c3:
        partner = st.selectbox("Partner type", sorted(df["PART_TYP"].unique()), key="ns_part")
        year = st.number_input("Year of establishment", config.YEAR_MIN, config.YEAR_MAX + 5, config.YEAR_MAX, key="ns_year")
        area = st.number_input("Area (ha)", 0.01, 10000.0, float(round(df["AREA_HA"].median(), 2)), key="ns_area")
    site = {"MUNI_CITY": muni, "BARANGAY": brgy, "TENURE": tenure, "ZONE": zone, "PART_TYP": partner,
            "YR_ESTAB": float(year), "AREA_HA": float(area)}
    commodity, species, probs = predict_new_site(site, df, t, best_name)
    st.markdown(f"**Predicted commodity:** {commodity} ({probs.iloc[0]:.0%}) &nbsp;|&nbsp; "
                f"**Most-planted tree for it here:** {species}")
    prob_df = pd.DataFrame({"Commodity": probs.index, "Probability": probs.values})
    fig = px.bar(prob_df, x="Probability", y="Commodity", orientation="h",
                 color_discrete_sequence=config.TEAL_PALETTE, title=f"Commodity probabilities ({best_name})")
    fig.update_layout(height=300, yaxis=dict(autorange="reversed"))
    show_chart(fig)
    interp("The commodity comes from the machine learning model. The tree is the species most often planted for that "
           "commodity in the same barangay (or municipality, or CENRO if the barangay has none), from the historical records.")


def render(ctx):
    df, fdf = ctx.df, ctx.fdf
    st.markdown("## Commodity Selection Recommendations")
    with st.spinner("Generating predictions..."):
        t = cached.get_trained(df)
        perf, _, _, _ = modeling.evaluate_models(t)
        best_name = modeling.pick_best(perf)
        pred, proba = predict_records(fdf, df, t, best_name)

    interp(f"Predictions use {best_name}, the best model on the test set. The model is trained on all {len(df):,} cleaned "
           f"records; the tables below show the {len(pred):,} parcel(s) in the current drill-down.")

    risk = (pred.groupby("MUNI_CITY").agg(Mean_Uncertainty=("Prediction_Uncertainty", "mean"),
                                          Records=("Predicted_Commodity", "size"))
            .reset_index().sort_values("Mean_Uncertainty", ascending=False))
    fig = px.bar(risk, x="Mean_Uncertainty", y="MUNI_CITY", orientation="h", color="Mean_Uncertainty",
                 color_continuous_scale="OrRd", title=f"Mean Prediction Uncertainty (1 − Confidence) by Municipality — {best_name}")
    fig.update_layout(height=380, yaxis_title="", xaxis_title="Mean Prediction Uncertainty")
    show_chart(fig)
    interp(f"{risk.iloc[0]['MUNI_CITY']} has the highest mean prediction uncertainty ({risk.iloc[0]['Mean_Uncertainty']:.3f}); "
           "it is the priority area for field verification and commodity review before seedling disbursement. "
           "A darker bar means the model is less sure.")

    st.markdown("### Predicted Commodity per Municipality")
    show_df(pd.crosstab(pred["MUNI_CITY"], pred["Predicted_Commodity"]))
    interp("Model-predicted commodity classes per municipality, as a basis for matching seedling production schedules to site-level predictions.")

    st.markdown("### Recommended Specific Tree per Municipality")
    sp = pd.crosstab(pred["MUNI_CITY"], pred["Recommended_Species"])
    try:
        show_df(sp.style.background_gradient(cmap=config.HEAT_TABLE_CMAP, axis=None))
    except Exception:
        show_df(sp)
    interp("Each parcel's predicted commodity is turned into a specific tree (for example Gmelina or Mahogany instead of just "
           "“Timber”) using the tree most planted for that commodity in the same barangay, then municipality, then CENRO.")

    st.markdown("### Commodity Probability Matrix — Mean Probability per Municipality")
    proba_df = pd.DataFrame(proba, columns=t.le.classes_, index=pred.index)
    proba_df["MUNI_CITY"] = pred["MUNI_CITY"].values
    show_df(proba_df.groupby("MUNI_CITY").mean().round(3))
    interp("Each cell is the mean predicted probability that a parcel in that municipality belongs to the commodity class. "
           "The highest column per row is the model's priority commodity for that municipality.")

    _new_site_form(ctx, t, best_name)

    st.markdown("### Record-Level Predictions")
    cols = ["FID", "UNIQ_ID", "MUNI_CITY", "BARANGAY", "TENURE", "ZONE", "PART_TYP", "YR_ESTAB", "AREA_HA",
            "COMMODITY", "SPECIES", "Predicted_Commodity", "Recommended_Species",
            "Prediction_Confidence", "Prediction_Uncertainty"]
    cols = [c for c in cols if c in pred.columns]
    show_df(pred[cols].head(500), hide_index=True)
    st.download_button("Download Record-Level Predictions (CSV)", data=pred[cols].to_csv(index=False).encode("utf-8"),
                       file_name="cenro_bunawan_ngp_predictions.csv", mime="text/csv")
    warn("About 80% of these parcels were also used to train the model, so their confidence is optimistic; use the test-set "
         "metrics for performance. Recommendations reflect historical NGP assignment patterns in CENRO Bunawan and do not "
         "include soil, climate, or seedling survival data. Validate them in the field before operational use.")
