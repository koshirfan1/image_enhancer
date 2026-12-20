"""Sidebar controls -> Settings (with one-click presets)."""
import streamlit as st

import config
from core import weights
from core.pipeline import Settings

TILE_OPTIONS = {"Auto (best)": -1, "128": 128, "192": 192, "256": 256, "384": 384, "512": 512, "Whole image": 0}
HALF_OPTIONS = ["Auto", "On", "Off"]
BG_MODES = ["Transparent", "White", "Black", "Custom color"]

DEFAULTS = {
    "use_ai": True, "sr_model": "Photo (best quality)", "scale": 4, "tile": "Auto (best)", "half": "Auto",
    "scratches": False, "scratch_sens": 0.5, "jpeg_fix": 0, "auto_levels": 0.0,
    "faces": False, "face_strength": 0.8,
    "denoise": 0, "sharpen": 0.3, "clahe": 0.0, "saturation": 1.0,
    "remove_bg": False, "bg_model": "u2net (quality)", "bg_mode": "Transparent",
    "bg_color": "#ffffff", "bg_feather": 1.0,
}

PRESETS = {
    "Custom": None,
    "Photo (balanced)": {"scale": 4, "sharpen": 0.3},
    "Old / damaged photo": {
        "scale": 4, "scratches": True, "scratch_sens": 0.5, "jpeg_fix": 2, "auto_levels": 0.7,
        "denoise": 4, "faces": True, "face_strength": 0.7, "sharpen": 0.2,
    },
    "Portrait": {"scale": 4, "faces": True, "face_strength": 0.8, "sharpen": 0.3, "saturation": 1.05},
    "Product cutout": {"scale": 2, "remove_bg": True, "bg_mode": "Transparent", "sharpen": 0.4},
    "Anime / illustration": {"sr_model": "Anime / illustration", "scale": 4, "sharpen": 0.1, "denoise": 0},
    "Fast preview": {"sr_model": "General (fast, light)", "scale": 2, "sharpen": 0.2},
}


def _apply_preset():
    values = PRESETS.get(st.session_state["preset"])
    if values is None:
        return
    for key, val in {**DEFAULTS, **values}.items():
        st.session_state[key] = val


def render_sidebar() -> Settings:
    for k, v in DEFAULTS.items():
        st.session_state.setdefault(k, v)

    with st.sidebar:
        (st.success if weights.has_gpu() else st.warning)(weights.device_info())

        st.selectbox("Preset", list(PRESETS), key="preset", on_change=_apply_preset,
                     help="Ek click mein sab settings. Phir neeche se tweak kar sakte hain.")

        with st.expander("AI Upscale + Speed", expanded=True):
            st.checkbox("Real-ESRGAN upscale", key="use_ai")
            st.selectbox("Upscale model", list(config.UPSCALE_MODELS), key="sr_model",
                         disabled=not st.session_state["use_ai"],
                         help="Photo: sab se achha detail. Anime: drawings/illustrations/cartoons. "
                              "General: bohot tez aur kam VRAM, quality thori kam.")
            st.select_slider("Upscale factor", options=[2, 3, 4], key="scale", disabled=not st.session_state["use_ai"])
            st.selectbox("Tile size", list(TILE_OPTIONS), key="tile",
                         help="Auto: free VRAM dekh kar sab se bara safe tile (sab se tez). Out of memory aaye to khud chhota kar leta hai.")
            st.selectbox("FP16", HALF_OPTIONS, key="half",
                         help="Auto: GPU par FP16 (tez). Agar output kharab ho to khud FP32 par chala jata hai.")

        with st.expander("Old photo restore"):
            st.checkbox("Scratches / lines hatao", key="scratches")
            st.slider("Scratch sensitivity", 0.0, 1.0, key="scratch_sens", disabled=not st.session_state["scratches"])
            st.slider("JPEG artifacts fix", 0, 3, key="jpeg_fix", help="Blocky/dhundle JPEG ke liye")
            st.slider("Auto levels (faded colors)", 0.0, 1.0, key="auto_levels", help="Fade rang aur color cast theek karta hai")

        with st.expander("Face restore (GFPGAN)"):
            st.checkbox("Chehra saaf karo", key="faces", help="Pehli baar ~340 MB model download hoga")
            st.slider("Strength", 0.1, 1.0, key="face_strength", disabled=not st.session_state["faces"],
                      help="Kam = original chehre ke qareeb, zyada = zyada saaf")

        with st.expander("Filters"):
            st.slider("Denoise (upscale se pehle)", 0, 20, key="denoise")
            st.slider("Sharpen", 0.0, 2.0, step=0.05, key="sharpen")
            st.slider("Local contrast (CLAHE)", 0.0, 4.0, step=0.1, key="clahe")
            st.slider("Saturation", 0.5, 1.5, step=0.05, key="saturation")

        with st.expander("Background remove"):
            st.checkbox("Background hatao", key="remove_bg")
            off = not st.session_state["remove_bg"]
            st.selectbox("Model", list(config.BG_MODELS), key="bg_model", disabled=off)
            st.selectbox("Background", BG_MODES, key="bg_mode", disabled=off)
            if st.session_state["bg_mode"] == "Custom color":
                st.color_picker("Color", key="bg_color", disabled=off)
            st.slider("Edge softness", 0.0, 5.0, step=0.5, key="bg_feather", disabled=off)

    g = st.session_state
    return Settings(
        use_ai=g["use_ai"], sr_model=config.UPSCALE_MODELS[g["sr_model"]], scale=g["scale"],
        tile=TILE_OPTIONS[g["tile"]], half=g["half"].lower(),
        scratches=g["scratches"], scratch_sens=g["scratch_sens"], jpeg_fix=g["jpeg_fix"], auto_levels=g["auto_levels"],
        faces=g["faces"], face_strength=g["face_strength"],
        denoise=g["denoise"], sharpen=g["sharpen"], clahe=g["clahe"], saturation=g["saturation"],
        remove_bg=g["remove_bg"], bg_model=config.BG_MODELS[g["bg_model"]], bg_mode=g["bg_mode"],
        bg_color=g["bg_color"], bg_feather=g["bg_feather"],
    )
