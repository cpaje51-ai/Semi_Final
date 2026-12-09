"""Entry point:  streamlit run app.py

This file only wires things together. Where to edit:
  config.py                  constants, species names, colors, coordinates
  core/data.py               cleaning + specific tree (species) extraction
  core/modeling.py           algorithms, training, metrics, baseline
  core/prediction.py         predictions and species recommendation
  ui/charts.py               heat map
  sections/<page>.py         one file per dashboard page
"""
import warnings

import streamlit as st

import config
from core import cached
from core.context import AppContext
from core.data import load_centroids
from sections import SECTIONS
from ui.styles import apply_styles

warnings.filterwarnings("ignore")
st.set_page_config(page_title=config.APP_TITLE, layout="wide", initial_sidebar_state="expanded")
apply_styles()
st.markdown(f'<p class="app-title">{config.APP_TITLE}</p>', unsafe_allow_html=True)
st.markdown(f'<p class="app-sub">{config.APP_SUBTITLE}</p>', unsafe_allow_html=True)

# ------------------------------------------------------------------ data input
st.sidebar.markdown("### Data Input")
uploaded = st.sidebar.file_uploader("Upload CENRO Bunawan NGP dataset (CSV or Excel)", type=["csv", "xlsx", "xls"])
coord_file = st.sidebar.file_uploader("Optional: barangay coordinates (CSV with MUNI_CITY, BARANGAY, lat, lon)", type=["csv"])

if uploaded is None:
    st.info("Awaiting dataset upload. Use the sidebar file uploader to load the CENRO Bunawan NGP dataset (CSV or Excel). "
            "No example dataset is bundled; the dashboard will not render until a valid file is provided.")
    st.stop()

try:
    clean = cached.get_clean_data(uploaded.getvalue(), uploaded.name)
except Exception as e:
    st.error(f"Dataset could not be parsed: {e}")
    st.stop()
df = clean.df
if len(df) == 0:
    st.warning("Cleaning pipeline reduced the dataset to zero valid records. Verify that the uploaded file contains the "
               "CENRO Bunawan NGP schema (MUNI_CITY, BARANGAY, TENURE, ZONE, PART_TYP, COMMODITY, YR_ESTAB, AREA_HA).")
    st.stop()

centroids = dict(config.BARANGAY_CENTROIDS)
if coord_file is not None:
    try:
        centroids.update(load_centroids(coord_file.getvalue()))
    except Exception as e:
        st.sidebar.error(f"Coordinate file ignored: {e}")

# ---------------------------------------------------------------- drill-down
st.sidebar.markdown("### Drill-Down Filter")
focus_muni = st.sidebar.selectbox("Focus Municipality", ["All Municipalities"] + sorted(df["MUNI_CITY"].unique().tolist()))
focus_brgy = "All Barangays"
if focus_muni != "All Municipalities":
    focus_brgy = st.sidebar.selectbox("Focus Barangay", ["All Barangays"] + sorted(df.loc[df["MUNI_CITY"] == focus_muni, "BARANGAY"].unique().tolist()))

fdf = df
if focus_muni != "All Municipalities":
    fdf = fdf[fdf["MUNI_CITY"] == focus_muni]
if focus_brgy != "All Barangays":
    fdf = fdf[fdf["BARANGAY"] == focus_brgy]
if len(fdf) == 0:
    st.warning("The selected drill-down combination yields zero records. Select a broader focus area.")
    st.stop()

st.sidebar.markdown("### Navigation")
page = st.sidebar.radio("Dashboard Sections", list(SECTIONS), label_visibility="collapsed")
st.sidebar.markdown("---")
st.sidebar.markdown(f"**Records in focus:** {len(fdf):,}")
st.sidebar.markdown(f"**Municipalities:** {fdf['MUNI_CITY'].nunique()}")
st.sidebar.markdown(f"**Barangays:** {fdf['BARANGAY'].nunique()}")
st.sidebar.markdown(f"**Commodity classes:** {fdf['COMMODITY'].nunique()}")
st.sidebar.markdown(f"**Specific trees:** {fdf['SPECIES'].nunique()}")

SECTIONS[page](AppContext(clean=clean, df=df, fdf=fdf, centroids=centroids,
                          focus_muni=focus_muni, focus_brgy=focus_brgy))
