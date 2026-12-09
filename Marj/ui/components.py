"""Small reusable pieces: KPI cards, note boxes, and table/chart wrappers."""
import streamlit as st


def kpi(label, value):
    st.markdown(f'<div class="kpi-card"><div class="kpi-label">{label}</div>'
                f'<div class="kpi-value">{value}</div></div>', unsafe_allow_html=True)


def interp(text):
    st.markdown(f'<div class="interp">{text}</div>', unsafe_allow_html=True)


def warn(text):
    st.markdown(f'<div class="warn-box">{text}</div>', unsafe_allow_html=True)


def justify(text):
    st.markdown(f'<div class="justify-box">{text}</div>', unsafe_allow_html=True)


# Newer Streamlit replaced use_container_width=True with width="stretch" (the old argument is being
# removed). These wrappers try the new form first so the app works on either version.
def show_df(data, **kw):
    try:
        st.dataframe(data, width="stretch", **kw)
    except Exception:
        st.dataframe(data, use_container_width=True, **kw)


def show_chart(fig, **kw):
    try:
        st.plotly_chart(fig, width="stretch", **kw)
    except Exception:
        st.plotly_chart(fig, use_container_width=True, **kw)
