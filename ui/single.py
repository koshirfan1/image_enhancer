"""Single-image tab."""
import time

import streamlit as st
import torch
from PIL import Image

import config
from core import analyze, pipeline
from ui.results import render_result


def render_single(settings):
    uploaded = st.file_uploader("Image chunein", type=config.SUPPORTED_TYPES, key="single_upload")
    if not uploaded:
        st.info("Upar se koi image upload karein. Sidebar mein Preset chun kar shuru kar sakte hain.")
        return

    img, src_alpha = pipeline.load_image(uploaded)
    h, w = img.shape[:2]
    st.write(f"Original: **{w} x {h}** px")
    if settings.use_ai and settings.sr_model == "esrgan" and analyze.looks_like_illustration(img):
        st.info("Hint: ye image illustration/anime jaisi lagti hai. Sidebar mein Upscale model "
                "**Anime / illustration** try karein, aksar behtar nateeja deta hai.")
    if pipeline.output_too_big(img.shape, settings):
        st.warning(f"Output {config.MAX_OUTPUT_SIDE} px se bara hoga. Scale kam karein ya image chhoti rakhein.")

    if st.button("Enhance karein", type="primary"):
        t0 = time.time()
        bar = st.progress(0.0, text="Shuru...")
        try:
            res = pipeline.enhance(
                img, settings, src_alpha,
                progress_cb=lambda p, text: bar.progress(min(max(p, 0.0), 1.0), text=text),
            )
            bar.progress(1.0, text=f"Ho gaya ({time.time() - t0:.1f} sec)")
            st.session_state["orig"] = Image.fromarray(img)
            st.session_state["result"] = pipeline.to_pil(res)
            st.session_state["notes"] = res.notes
        except torch.cuda.OutOfMemoryError:
            bar.empty()
            st.error("GPU memory khatam ho gayi, tile size chhota karein ya image chhoti rakhein.")
        except Exception as e:  # noqa: BLE001
            bar.empty()
            st.error(f"Error: {e}")

    if "result" in st.session_state:
        render_result(st.session_state["orig"], st.session_state["result"], st.session_state.get("notes", ()))
