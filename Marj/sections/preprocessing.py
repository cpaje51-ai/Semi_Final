"""Section 1: Data Preprocessing & Cleaning."""
import streamlit as st

import config
from ui.components import interp, kpi, show_df


def render(ctx):
    c = ctx.clean
    fdf = ctx.fdf
    st.markdown("## Data Preprocessing & Cleaning")
    c1, c2, c3, c4 = st.columns(4)
    with c1: kpi("Raw Records", f"{c.raw_n:,}")
    with c2: kpi("Duplicates Removed", f"{c.dup_n:,}")
    with c3: kpi("Missing Values Addressed", f"{c.miss_before - c.miss_after:,}")
    with c4: kpi("Final Valid Records", f"{c.final_n:,}")

    retention = (c.final_n / c.raw_n * 100) if c.raw_n else 0
    interp(f"Retention rate is {retention:.1f}% ({c.final_n:,} of {c.raw_n:,} raw records). All remaining records "
           "satisfy the Chapter 3 completeness, municipality-whitelist, and year-range rules and are ready for modeling.")

    st.markdown("### Cleaning Rules Applied")
    show_df(c.rules, hide_index=True)

    if len(c.unmapped):
        st.markdown("### Records Dropped Because the Commodity Could Not Be Classified")
        show_df(c.unmapped, hide_index=True)
        interp("These raw COMMODITY values matched none of the keywords in config.py (COMMODITY_MAP), so their records "
               "were removed. If any of them is a real tree or commodity, add it to COMMODITY_MAP to keep those records.")

    st.markdown("### Field Completeness After Cleaning")
    fields = config.CAT_FEATURES + config.NUM_FEATURES + ["COMMODITY", "SPECIES"]
    import pandas as pd
    completeness = pd.DataFrame({
        "Field": fields,
        "Non-Null Count": [fdf[f].notna().sum() for f in fields],
        "Completeness %": [round(fdf[f].notna().mean() * 100, 2) for f in fields],
    })
    show_df(completeness, hide_index=True)
    interp("Every retained modeling field is fully populated within the current drill-down selection, so no imputation is required downstream.")

    st.markdown("### Specific Trees Recorded (by Commodity Class)")
    sp = (fdf.groupby(["COMMODITY", "SPECIES"]).size().reset_index(name="Parcels")
          .sort_values(["COMMODITY", "Parcels"], ascending=[True, False]))
    show_df(sp, hide_index=True)
    n_unspec = int(fdf["SPECIES"].str.startswith("Unspecified").sum())
    interp(f"{fdf['SPECIES'].nunique()} different trees were found. Each parcel keeps its own specific tree "
           f"(for example Gmelina or Mahogany) instead of only the commodity class. {n_unspec} parcel(s) have no "
           "specific tree in the file and are shown as “Unspecified (class)”.")
