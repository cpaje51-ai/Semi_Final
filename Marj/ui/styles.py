import streamlit as st

CSS = """
<style>
    .stApp { background-color: #f5f7fa; }
    h1, h2, h3 { color: #1a4d4d; font-family: 'Segoe UI', sans-serif; }

    .app-title { font-size: 2.2rem; font-weight: 800; color: #0f3d3d; letter-spacing: -0.5px; margin-bottom: 0; margin-top: 1rem; }
    .app-sub { font-size: 1rem; color: #4a6b6b; margin-top: 0; margin-bottom: 1.5rem; }

    .kpi-card { background: linear-gradient(135deg, #0f5c5c 0%, #1a8080 100%); color: #ffffff;
                padding: 1.2rem 1.4rem; border-radius: 10px; box-shadow: 0 4px 12px rgba(0,0,0,0.1); margin-bottom: 1rem; }
    .kpi-label { font-size: 0.8rem; text-transform: uppercase; letter-spacing: 1px; opacity: 0.85; margin-bottom: 0.3rem; }
    .kpi-value { font-size: 2.4rem; font-weight: 800; line-height: 1.1; }

    .interp { background-color: #e8f3f3; border-left: 5px solid #1a8080; padding: 0.8rem 1.2rem;
              border-radius: 4px; font-size: 0.95rem; color: #0f3d3d; margin: 0.5rem 0 1.5rem 0; }
    .warn-box { background-color: #fff4e5; border-left: 5px solid #d97a00; padding: 0.8rem 1.2rem;
                border-radius: 4px; font-size: 0.9rem; color: #6b4200; margin: 0.5rem 0 1rem 0; }
    .justify-box { background-color: #eef2f7; border-left: 5px solid #35558a; padding: 0.8rem 1.2rem;
                   border-radius: 4px; font-size: 0.9rem; color: #1e2f4d; margin: 0.5rem 0 1rem 0; }

    section[data-testid="stSidebar"] { background-color: #ffffff; border-right: 1px solid #e0e0e0; }
    section[data-testid="stSidebar"] h3 { color: #0f3d3d; margin-top: 1rem; }
    section[data-testid="stSidebar"] label { color: #333333 !important; font-weight: 600; }

    section[data-testid="stSidebar"] div[data-baseweb="select"] > div {
        background-color: #f9f9f9 !important; border-color: #cccccc !important; color: #333333 !important; }

    section[data-testid="stSidebar"] .stRadio > div { gap: 0.4rem; }
    section[data-testid="stSidebar"] .stRadio label {
        background-color: #f9f9f9; border: 1.5px solid #e0e0e0; border-radius: 6px;
        padding: 0.6rem 0.9rem; margin: 0; width: 100%; cursor: pointer;
        font-weight: 600; font-size: 0.9rem; transition: all 0.2s ease-in-out; color: #333333; }
    section[data-testid="stSidebar"] .stRadio label:hover { background-color: #f0f0f0; border-color: #cccccc; }
    section[data-testid="stSidebar"] .stRadio label[data-checked="true"],
    section[data-testid="stSidebar"] .stRadio input:checked + div {
        background-color: #0f3d3d !important; color: #ffffff !important; border-color: #0f3d3d; box-shadow: 0 2px 6px rgba(0,0,0,0.1); }
    section[data-testid="stSidebar"] .stRadio input:checked + div p { color: #ffffff !important; font-weight: 800; }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child { display: none; }

    .stDataFrame { font-size: 0.85rem; }
</style>
"""


def apply_styles():
    st.markdown(CSS, unsafe_allow_html=True)
