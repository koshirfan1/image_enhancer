"""Result display: slider compare, side-by-side, downloads."""
import io

import streamlit as st

from core.pipeline import save_result
from ui.compare import render_compare


def render_result(orig, result, notes=()):
    for n in notes:
        st.caption(f"✔ {n}")

    tab_slider, tab_side = st.tabs(["Slider + Zoom", "Side by side"])
    with tab_slider:
        render_compare(orig, result)
    with tab_side:
        c1, c2 = st.columns(2)
        c1.image(orig, caption=f"Before ({orig.width} x {orig.height})", width="stretch")
        c2.image(result, caption=f"After ({result.width} x {result.height})", width="stretch")

    png = io.BytesIO()
    result.save(png, format="PNG")
    d1, d2, d3 = st.columns(3)
    d1.download_button("PNG download", png.getvalue(), file_name="enhanced.png", mime="image/png")

    jpg = io.BytesIO()
    result.convert("RGB").save(jpg, format="JPEG", quality=95)
    d2.download_button("JPG download", jpg.getvalue(), file_name="enhanced.jpg", mime="image/jpeg")

    if d3.button("output/ folder mein save"):
        st.success(f"Saved: {save_result(result)}")
