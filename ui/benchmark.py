"""Benchmark tab: compare upscale models on your own image."""
import io

import pandas as pd
import streamlit as st

import config
from core import benchmark, pipeline, registry, zoo


def render_benchmark():
    st.caption("Image ke beech ka hissa har model se 4x hota hai. Pehli baar chalane par models download hote hain "
               "(load/download ka waqt 'Seconds' mein shamil nahi).")
    uploaded = st.file_uploader("Image", type=config.SUPPORTED_TYPES, key="bench_upload")
    models = zoo.choices()
    picked = st.multiselect("Models", list(models), default=list(config.UPSCALE_MODELS), key="bench_models")
    mode = st.radio("Mode", ["Visual", "Reference (PSNR/SSIM)"], horizontal=True, key="bench_mode",
                    help="Reference: sharp image ka hissa 4x chhota karke wapas banaya jata hai aur asal se milaya jata hai.")
    crop = st.select_slider("Input crop (px)", options=[128, 192, 256, 384], value=192, key="bench_crop")

    if st.button("Benchmark chalayein", type="primary", disabled=not (uploaded and picked)):
        bar = st.progress(0.0, text="Shuru...")
        try:
            img, _ = pipeline.load_image(uploaded)
            results = benchmark.run(
                img, {label: models[label] for label in picked}, crop,
                reference=mode.startswith("Reference"), loader=registry.get_esrgan,
                progress_cb=lambda p, label: bar.progress(p, text=f"{label}..."),
            )
            buf = io.BytesIO()
            benchmark.contact_sheet(results).save(buf, format="PNG")
            st.session_state["bench_results"] = results
            st.session_state["bench_sheet"] = buf.getvalue()
            bar.progress(1.0, text="Ho gaya")
        except Exception as e:  # noqa: BLE001
            bar.empty()
            st.error(f"Error: {e}")

    results = st.session_state.get("bench_results")
    if not results:
        return
    st.image(st.session_state["bench_sheet"], width="stretch")
    st.dataframe(pd.DataFrame([{
        "Model": r.name,
        "Seconds": round(r.seconds, 2) if r.seconds else None,
        "PSNR (dB)": None if r.psnr is None else round(r.psnr, 2),
        "SSIM": None if r.ssim is None else round(r.ssim, 4),
        "Error": r.error,
    } for r in results if r.name != "Original (asal)"]), hide_index=True, width="stretch")
    st.caption("PSNR/SSIM zyada = asal ke qareeb, lekin smooth results ko zyada number milte hain. "
               "Aakhri faisla aankh se karein.")
    st.download_button("Sheet download (PNG)", st.session_state["bench_sheet"], file_name="benchmark.png", mime="image/png")
