"""Entry point: streamlit run app.py"""
import streamlit as st

from ui.batch import render_batch
from ui.history import render_history
from ui.sidebar import render_sidebar
from ui.single import render_single

st.set_page_config(page_title="Image Enhancer", page_icon="🖼️", layout="wide")
st.title("🖼️ Local Image Enhancer")
st.caption("Sab kuch aapke PC par chalta hai, koi image online nahi jati.")

settings = render_sidebar()

tab_single, tab_batch, tab_history = st.tabs(["Single image", "Batch (bohot saari images)", "History + Compare"])
with tab_single:
    render_single(settings)
with tab_batch:
    render_batch(settings)
with tab_history:
    render_history()
