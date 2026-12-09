"""Streamlit cache wrappers. Everything slow is cached here so the other modules stay plain Python."""
import streamlit as st

from core import data, modeling


@st.cache_data(show_spinner=False)
def get_clean_data(file_bytes, filename):
    return data.clean_dataset(file_bytes, filename)


@st.cache_resource(show_spinner=False)
def get_trained(df_train):
    return modeling.train_models(df_train)


@st.cache_resource(show_spinner=False)
def get_gridsearch(df_train):
    return modeling.grid_search_rf(df_train)
