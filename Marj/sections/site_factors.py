"""Section 2: Site Factors of Commodity Suitability (heat map, rankings, allocation matrices)."""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

import config
from core.data import build_centroid_index, find_centroid
from ui.charts import heat_map
from ui.components import interp, show_chart, show_df, warn


def _style(pivot):
    """Shade a count table: the darker the cell, the higher the count."""
    try:
        return pivot.style.background_gradient(cmap=config.HEAT_TABLE_CMAP, axis=None)
    except Exception:          # matplotlib missing
        return pivot


def render(ctx):
    fdf, centroids = ctx.fdf, ctx.centroids
    st.markdown("## Site Factors of Commodity Suitability")

    geo = fdf.groupby(["MUNI_CITY", "BARANGAY"]).agg(
        Records=("COMMODITY", "size"), Area_HA=("AREA_HA", "sum"),
        Species_Count=("SPECIES", "nunique")).reset_index()
    index = build_centroid_index(centroids)
    coords = [find_centroid(index, m, b) for m, b in zip(geo["MUNI_CITY"], geo["BARANGAY"])]
    geo["lat"] = [c[0] for c in coords]
    geo["lon"] = [c[1] for c in coords]
    mappable = geo.dropna(subset=["lat", "lon"])

    st.markdown("### Heat Map of NGP Parcels")
    if len(mappable) == 0:
        warn("No barangay coordinates are available for the current selection. Upload a barangay coordinate CSV "
             "(MUNI_CITY, BARANGAY, lat, lon) in the sidebar to draw the heat map.")
    else:
        cc1, cc2 = st.columns([1, 1])
        with cc1:
            weight = st.radio("Heat shows", ["Number of parcels", "Area (hectares)"], horizontal=True)
        with cc2:
            radius = st.slider("Heat spread (pixels)", 15, 90, 40)
        col, label = ("Records", "Parcels") if weight == "Number of parcels" else ("Area_HA", "Hectares")
        show_chart(heat_map(mappable, col, label, radius))

        top = mappable.sort_values(col, ascending=False).iloc[0]
        interp(f"The darkest area is {top['BARANGAY']}, {top['MUNI_CITY']} ({int(top['Records'])} parcels, "
               f"{top['Area_HA']:.1f} ha). Reading the map: <b>the darker the color, the higher the number of "
               f"{'parcels' if col == 'Records' else 'hectares'}</b>; pale yellow means few, dark red/maroon means the "
               "highest concentration. Hover the small dots for barangay details.")

        mapped_parcels = int(mappable["Records"].sum())
        total = int(geo["Records"].sum())
        unmapped = geo[geo[["lat", "lon"]].isna().any(axis=1)]
        if len(unmapped):
            warn(f"Only {mapped_parcels} of {total} parcels ({mapped_parcels / total:.0%}) are on the map. "
                 f"{len(unmapped)} barangay(s) have no coordinates: "
                 f"{', '.join(unmapped['BARANGAY'].astype(str).head(15))}{' ...' if len(unmapped) > 15 else ''}. "
                 "Upload a coordinate CSV in the sidebar, or add them to BARANGAY_CENTROIDS in config.py.")

    agg = geo.groupby("MUNI_CITY").agg(Records=("Records", "sum"), Area_HA=("Area_HA", "sum")).reset_index()
    agg = agg.sort_values("Records", ascending=False)
    fig_rank = px.bar(agg.sort_values("Records"), x="Records", y="MUNI_CITY", orientation="h",
                      color="Records", color_continuous_scale="Teal", title="Municipality Ranking by Record Count")
    fig_rank.update_layout(height=350, margin=dict(l=10, r=10, t=40, b=10), yaxis_title="", xaxis_title="Records")
    show_chart(fig_rank)
    if len(agg) >= 3:
        interp(f"Top three: {', '.join(agg.head(3)['MUNI_CITY'].tolist())}. Lowest-ranked: {agg.iloc[-1]['MUNI_CITY']}.")

    # ---- allocation matrix: species or commodity class
    st.markdown("### Resource Allocation Matrix — Counts by Municipality and Barangay")
    level = st.radio("Show columns by", ["Specific tree (species)", "Commodity class"], horizontal=True, key="matrix_level")
    by = "SPECIES" if level.startswith("Specific") else "COMMODITY"
    pivot = pd.crosstab([fdf["MUNI_CITY"], fdf["BARANGAY"]], fdf[by])
    show_df(_style(pivot))
    interp("Cells show how many NGP parcels of each "
           f"{'specific tree' if by == 'SPECIES' else 'commodity class'} exist per barangay; the darker the cell, the "
           "more parcels. Use it to allocate seedling stock and extension officers to the exact administrative unit.")

    st.markdown("### Which Trees Make Up Each Commodity Class")
    comp = fdf.groupby(["COMMODITY", "SPECIES"]).size().reset_index(name="Parcels")
    fig_comp = px.bar(comp, x="COMMODITY", y="Parcels", color="SPECIES", title="Specific Trees within Each Commodity Class",
                      color_discrete_sequence=px.colors.qualitative.Safe)
    fig_comp.update_layout(height=420, margin=dict(l=10, r=10, t=40, b=10), xaxis_title="Commodity class")
    show_chart(fig_comp)
    interp("Each bar is one commodity class; the colored blocks are the specific trees inside it. For example, a parcel "
           "of Gmelina is counted as Gmelina here and belongs to the Timber class.")

    st.markdown("### Establishment Year vs. Area")
    color_by = "SPECIES" if level.startswith("Specific") else "COMMODITY"
    fig_sc = px.scatter(fdf, x="YR_ESTAB", y="AREA_HA", color=color_by, size="AREA_HA",
                        hover_data=["MUNI_CITY", "BARANGAY", "TENURE", "COMMODITY", "SPECIES"],
                        title=f"Establishment Year vs. Area by {'Specific Tree' if color_by == 'SPECIES' else 'Commodity'}",
                        color_discrete_sequence=px.colors.qualitative.Safe)
    fig_sc.update_layout(height=420, margin=dict(l=10, r=10, t=40, b=10))
    show_chart(fig_sc)
    interp("Clusters at low area and mid-years indicate smallholder parcels; large-area outliers indicate industrial-scale "
           "plantings and should be reviewed for tenure and commodity consistency.")
