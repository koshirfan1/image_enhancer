"""Batch tab: many images, same settings, one output folder."""
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

import config
from core import batch

ZIP_LIMIT_MB = 400


def render_batch(settings):
    st.caption("Sidebar ki settings sab images par lagti hain. Ek image fail ho to baqi chalti rehti hain.")

    mode = st.radio("Source", ["Files upload karein", "Folder se"], horizontal=True, key="batch_mode")
    sources = []
    if mode == "Files upload karein":
        files = st.file_uploader("Images chunein (ek se zyada)", type=config.SUPPORTED_TYPES,
                                 accept_multiple_files=True, key="batch_files")
        sources = [(f.name, f) for f in files or []]
    else:
        folder = st.text_input("Folder ka path", value=str(config.INPUT_DIR), key="batch_folder")
        paths = batch.list_images(folder)
        st.caption(f"{len(paths)} images mili" if paths else "Is folder mein koi image nahi mili (ya folder maujood nahi).")
        sources = [(p.name, p) for p in paths]

    c1, c2, c3 = st.columns([1, 1, 2])
    fmt = c1.selectbox("Output format", list(batch.FORMATS), key="batch_fmt")
    quality = c2.slider("Quality (JPG/WEBP)", 60, 100, 95, key="batch_quality", disabled=fmt == "PNG")
    base = c3.text_input("Output folder", value=str(config.OUTPUT_DIR), key="batch_out")
    if settings.remove_bg and fmt == "JPG" and settings.bg_mode == "Transparent":
        st.warning("JPG mein transparency nahi hoti, in files ka output PNG banega.")

    if st.button("Batch shuru karein", type="primary", disabled=not sources):
        out_dir = Path(base).expanduser() / f"batch_{datetime.now():%Y%m%d_%H%M%S}"
        bar = st.progress(0.0, text="Shuru...")

        def cb(i, n, name, frac, text):
            bar.progress(min((i + frac) / n, 1.0), text=f"[{i + 1}/{n}] {name} - {text}")

        items = batch.run_batch(sources, settings, out_dir, fmt, quality, cb)
        bar.progress(1.0, text="Batch mukammal")
        st.session_state["batch_items"] = items
        st.session_state["batch_out_dir"] = str(out_dir)

    items = st.session_state.get("batch_items")
    if not items:
        return

    ok = [i for i in items if i.ok]
    st.success(f"{len(ok)} / {len(items)} images ho gayin. Folder: {st.session_state['batch_out_dir']}")
    st.dataframe(
        pd.DataFrame([{
            "File": i.name,
            "Status": "OK" if i.ok else "Fail",
            "Size": i.out_size,
            "Seconds": round(i.seconds, 1),
            "Error": i.error,
        } for i in items]),
        hide_index=True, width="stretch",
    )

    if ok:
        mb = batch.total_size_mb(items)
        if mb <= ZIP_LIMIT_MB:
            st.download_button(f"ZIP download ({mb:.0f} MB)", batch.make_zip(items),
                               file_name="enhanced_images.zip", mime="application/zip")
        else:
            st.info(f"Output {mb:.0f} MB hai, ZIP nahi banaya. Files folder mein maujood hain.")
