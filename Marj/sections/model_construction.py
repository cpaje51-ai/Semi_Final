"""Section 3: Predictive Model Construction."""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

import config
from core import cached
from ui.components import interp, justify, show_chart, show_df, warn


def render(ctx):
    df = ctx.df
    st.markdown("## Predictive Model Construction")
    justify("Random Forest is the primary algorithm because it handles mixed categorical-numeric features, resists "
            "overfitting through bagging, and produces native feature importances. Support Vector Machine, Gradient "
            "Boosting, and XGBoost are trained as comparators. Hyperparameters for Random Forest are selected via "
            "GridSearchCV over n_estimators, max_depth, min_samples_split, and min_samples_leaf with 10-fold stratified "
            "cross-validation. A fixed 80/20 train-test split with stratification preserves class proportions. Macro and "
            "weighted averages are both reported to manage class imbalance. The models are always trained on the full "
            "cleaned dataset, so the sidebar drill-down only changes what is displayed, not the model.")

    with st.spinner("Training classifiers, running grid search, and scoring 10-fold CV..."):
        best_params, best_cv = cached.get_gridsearch(df)
        t = cached.get_trained(df)

    for name, why in t.skipped.items():
        warn(f"{name} was skipped: {why}.")

    st.markdown("### Grid Search Result — Random Forest")
    st.markdown(f"Best parameters: `{best_params}` | Best 10-fold cross-validated macro-F1: **{best_cv:.4f}**")
    interp("Grid search selected the hyperparameter combination that maximized macro-averaged F1 under stratified "
           "cross-validation, balancing precision and recall across all commodity classes rather than favoring the majority class.")

    st.markdown("### 10-Fold Cross-Validation Summary")
    rows = []
    for name, scores in t.cv_scores.items():
        valid = scores[~np.isnan(scores)]
        rows.append({"Model": name,
                     "CV F1 Mean": round(float(np.mean(valid)), 4) if len(valid) else np.nan,
                     "CV F1 Std": round(float(np.std(valid)), 4) if len(valid) else np.nan})
    cv_df = pd.DataFrame(rows).sort_values("CV F1 Mean", ascending=False)
    show_df(cv_df, hide_index=True)
    if len(cv_df):
        interp(f"{cv_df.iloc[0]['Model']} has the highest cross-validated macro-F1 ({cv_df.iloc[0]['CV F1 Mean']:.4f}). "
               "A low standard deviation means the score is stable across folds.")

    st.markdown("### Class Distribution in Modeling Set")
    dist = df["COMMODITY"].value_counts().reset_index()
    dist.columns = ["Commodity", "Count"]
    fig = px.bar(dist, x="Commodity", y="Count", color="Commodity",
                 color_discrete_sequence=config.TEAL_PALETTE, title="Commodity Class Distribution")
    fig.update_layout(height=350, showlegend=False)
    show_chart(fig)
    ratio = dist["Count"].max() / dist["Count"].min()
    if ratio > 1.5:
        warn(f"Class imbalance detected (majority:minority ratio = {ratio:.2f}:1). Macro-averaged precision, recall, and "
             "F1 are reported alongside weighted averages so that minority-class performance is not masked.")
    interp(f"Dominant class is {dist.iloc[0]['Commodity']} with {dist.iloc[0]['Count']} records; "
           f"rarest is {dist.iloc[-1]['Commodity']} with {dist.iloc[-1]['Count']} records.")
