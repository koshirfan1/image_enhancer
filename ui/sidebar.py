"""Sidebar controls -> Settings (with one-click presets)."""
import importlib.util

import streamlit as st

import config
from core import weights, zoo
from core.pipeline import Settings

TILE_OPTIONS = {"Auto (best)": -1, "128": 128, "192": 192, "256": 256, "384": 384, "512": 512, "Whole image": 0}
HALF_OPTIONS = ["Auto", "On", "Off"]
BG_MODES = ["Transparent", "White", "Black", "Custom color"]
TTA_OPTIONS = {"Off": 1, "x4 (4x slow)": 4, "x8 (8x slow)": 8}

# Quality tiers only change speed/quality settings; restore, faces, filters etc. stay as they are.
QUALITY_TIERS = {
    "Custom": None,
    "Fast": {"sr_model": "General (fast, light)", "auto_tune": False, "tta": "Off"},
    "Balanced": {"sr_model": "Photo (best quality)", "tta": "Off"},
    "Max": {"sr_model": "Photo (best quality)", "tta": "x8 (8x slow)"},
}

DEFAULTS = {
    "use_ai": True, "sr_model": "Photo (best quality)", "scale": 4, "tile": "Auto (best)", "half": "Auto",
    "target": "Scale factor (2x/3x/4x)", "custom_long_side": 2560, "auto_tune": False,
    "ai_strength": 1.0, "grain": 0.0, "tta": "Off",
    "scratches": False, "scratch_sens": 0.5, "jpeg_fix": 0, "auto_levels": 0.0,
    "colorize": False, "color_model": "Standard (57 MB)", "color_strength": 1.0,
    "faces": False, "face_model": "GFPGAN 1.4 (340 MB)", "face_fidelity": 0.7, "face_strength": 0.8,
    "denoise": 0, "sharpen": 0.3, "clahe": 0.0, "saturation": 1.0,
    "remove_bg": False, "bg_model": "u2net (quality)", "bg_mode": "Transparent",
    "bg_color": "#ffffff", "bg_feather": 1.0,
}

PRESETS = {
    "Custom": None,
    "AI HD Scaler (4K)": {"target": "4K UHD (3840 px)", "auto_tune": True, "sharpen": 0.3, "ai_strength": 0.9, "grain": 0.1},
    "AI HD Scaler (1080p)": {"target": "HD 1080p (1920 px)", "auto_tune": True, "sharpen": 0.3},
    "Photo (balanced)": {"scale": 4, "sharpen": 0.3},
    "Old / damaged photo": {
        "scale": 4, "scratches": True, "scratch_sens": 0.5, "jpeg_fix": 2, "auto_levels": 0.7,
        "denoise": 4, "faces": True, "face_strength": 0.7, "sharpen": 0.2,
    },
    "Portrait": {"scale": 4, "faces": True, "face_strength": 0.8, "sharpen": 0.3, "saturation": 1.05},
    "Product cutout": {"scale": 2, "remove_bg": True, "bg_mode": "Transparent", "sharpen": 0.4},
    "B&W to color": {
        "colorize": True, "color_strength": 1.0, "scratches": True, "jpeg_fix": 1, "auto_levels": 0.5,
        "scale": 4, "sharpen": 0.2,
    },
    "Anime / illustration": {"sr_model": "Anime / illustration", "scale": 4, "sharpen": 0.1, "denoise": 0},
    "Fast preview": {"sr_model": "General (fast, light)", "scale": 2, "sharpen": 0.2},
}


def _rev(mapping, value, default):
    for label, v in mapping.items():
        if v == value:
            return label
    return default


def apply_settings(d: dict):
    """Load a saved Settings dict (from history) back into the sidebar widgets.

    Use as a button on_click callback (widget state can only be set before widgets are drawn).
    """
    special = {"sr_model", "tile", "half", "color_model", "bg_model", "target", "tta", "face_model"}
    state = {k: d.get(k, v) for k, v in DEFAULTS.items() if k not in special}
    state["face_model"] = _rev(config.FACE_MODELS, d.get("face_model"), DEFAULTS["face_model"])
    state["tta"] = _rev(TTA_OPTIONS, d.get("tta", 1), DEFAULTS["tta"])
    state["target"] = _rev(config.TARGETS, d.get("target", "scale"), DEFAULTS["target"])
    state["sr_model"] = _rev(zoo.choices(), d.get("sr_model"), DEFAULTS["sr_model"])
    state["tile"] = _rev(TILE_OPTIONS, d.get("tile", -1), DEFAULTS["tile"])
    half = str(d.get("half", "auto")).capitalize()
    state["half"] = half if half in HALF_OPTIONS else DEFAULTS["half"]
    state["color_model"] = _rev(config.COLOR_MODELS, d.get("color_model"), DEFAULTS["color_model"])
    state["bg_model"] = _rev(config.BG_MODELS, d.get("bg_model"), DEFAULTS["bg_model"])
    for k, v in state.items():
        st.session_state[k] = v
    st.session_state["preset"] = "Custom"


def _apply_quality():
    for key, val in (QUALITY_TIERS.get(st.session_state["quality_tier"]) or {}).items():
        st.session_state[key] = val


def _apply_preset():
    values = PRESETS.get(st.session_state["preset"])
    if values is None:
        return
    for key, val in {**DEFAULTS, **values}.items():
        st.session_state[key] = val


def _model_zoo_panel(selected_key):
    with st.expander("Model zoo (aur upscalers)"):
        if importlib.util.find_spec("spandrel") is None:
            st.warning("Zoo models ke liye requirements-zoo.txt ke steps follow karein "
                       "(pehle CUDA torchvision, phir spandrel).")
        e = zoo.entry(selected_key)
        if e:
            st.info(f"**{e.label}**: {e.note}\n\nScale {e.scale}x, ~{e.size_mb} MB. License: {e.license}")
        st.caption(f"Apni `.pth` / `.safetensors` upscaler files yahan daalein, phir page refresh karein:\n\n`{config.ZOO_DIR}`")
        st.caption(f"Local files: {len(zoo.local_files())}. Sirf bharosemand jagah se download ki hui files use karein.")


def render_sidebar() -> Settings:
    for k, v in DEFAULTS.items():
        st.session_state.setdefault(k, v)
    models = zoo.choices()
    if st.session_state["sr_model"] not in models:  # e.g. a local file was removed
        st.session_state["sr_model"] = DEFAULTS["sr_model"]

    with st.sidebar:
        (st.success if weights.has_gpu() else st.warning)(weights.device_info())

        st.selectbox("Preset", list(PRESETS), key="preset", on_change=_apply_preset,
                     help="Ek click mein sab settings. Phir neeche se tweak kar sakte hain.")

        with st.expander("AI Upscale + Speed", expanded=True):
            st.selectbox("Quality", list(QUALITY_TIERS), key="quality_tier", on_change=_apply_quality,
                         help="Fast: halka model, jaldi. Balanced: best model. Max: best model + self-ensemble (8x slow).")
            st.checkbox("Real-ESRGAN upscale", key="use_ai")
            ai_on = st.session_state["use_ai"]
            st.selectbox("Output size", list(config.TARGETS), key="target", disabled=not ai_on,
                         help="Scale factor: 2x/3x/4x. Ya seedha HD/4K/8K chunein: image ki lambi side us size ki hogi "
                              "(zaroorat ho to 2 pass mein, 16x tak).")
            by_scale = config.TARGETS[st.session_state["target"]] == "scale"
            if config.TARGETS[st.session_state["target"]] == "custom":
                st.number_input("Lambi side (px)", 256, config.MAX_OUTPUT_SIDE, step=128, key="custom_long_side",
                                disabled=not ai_on)
            st.select_slider("Upscale factor", options=[2, 3, 4], key="scale", disabled=not (ai_on and by_scale))
            st.checkbox("Auto-tune", key="auto_tune", disabled=not ai_on,
                        help="Image dekh kar khud model (photo/anime) aur zaroori denoise + JPEG fix chunta hai.")
            tuned = st.session_state["auto_tune"]
            st.selectbox("Upscale model", list(models), key="sr_model",
                         disabled=not ai_on or tuned,
                         help="Photo: sab se achha detail. Anime: drawings/illustrations/cartoons. "
                              "General: bohot tez aur kam VRAM. [zoo] models pehli baar download hote hain. "
                              "Auto-tune on ho to model khud chuna jata hai.")
            st.slider("AI strength", 0.0, 1.0, step=0.05, key="ai_strength", disabled=not ai_on,
                      help="1.0 = poora AI detail. Result 'plastic' ya 'painted' lage to kam karein (simple upscale se mix hota hai).")
            st.slider("Natural grain", 0.0, 1.0, step=0.05, key="grain",
                      help="Halka film grain, AI ki zyada smooth look chhupata hai.")
            st.selectbox("Self-ensemble", list(TTA_OPTIONS), key="tta", disabled=not ai_on,
                         help="Image ko ghuma/palat kar kai baar upscale karke average: thora saaf, kam artifacts, "
                              "lekin 4-8x slow. Texture halki si narm ho sakti hai.")
            st.selectbox("Tile size", list(TILE_OPTIONS), key="tile",
                         help="Auto: free VRAM dekh kar sab se bara safe tile (sab se tez). Out of memory aaye to khud chhota kar leta hai.")
            st.selectbox("FP16", HALF_OPTIONS, key="half",
                         help="Auto: GPU par FP16 (tez). Agar output kharab ho to khud FP32 par chala jata hai.")

        _model_zoo_panel(models[st.session_state["sr_model"]])

        with st.expander("Old photo restore"):
            st.checkbox("Scratches / lines hatao", key="scratches")
            st.slider("Scratch sensitivity", 0.0, 1.0, key="scratch_sens", disabled=not st.session_state["scratches"])
            st.slider("JPEG artifacts fix", 0, 3, key="jpeg_fix", help="Blocky/dhundle JPEG ke liye")
            st.slider("Auto levels (faded colors)", 0.0, 1.0, key="auto_levels", help="Fade rang aur color cast theek karta hai")

        with st.expander("Colorize (B&W -> color)"):
            st.checkbox("Rang bharo", key="colorize", help="Black & white, sepia ya bohot faded photos ke liye")
            off = not st.session_state["colorize"]
            st.slider("Color strength", 0.3, 1.5, step=0.05, key="color_strength", disabled=off,
                      help="1.0 = normal. Rang phikay lagein to badhayein.")
            st.selectbox("Colorize model", list(config.COLOR_MODELS), key="color_model", disabled=off)

        with st.expander("Face restore"):
            st.checkbox("Chehra saaf karo", key="faces", help="Model pehli baar use par download hota hai")
            no_face = not st.session_state["faces"]
            st.selectbox("Face model", list(config.FACE_MODELS), key="face_model", disabled=no_face,
                         help="GFPGAN: tez, smooth. CodeFormer: bigre/dhundle chehron par aksar behtar (non-commercial license).")
            if config.FACE_MODELS[st.session_state["face_model"]] == "codeformer":
                st.slider("Fidelity (asal se qareeb)", 0.0, 1.0, step=0.05, key="face_fidelity", disabled=no_face,
                          help="Zyada = asal shakal ke qareeb. Kam = zyada saaf, lekin shakal badal sakti hai.")
            st.slider("Strength", 0.1, 1.0, key="face_strength", disabled=no_face,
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
        use_ai=g["use_ai"], sr_model=models[g["sr_model"]], scale=g["scale"],
        target=config.TARGETS[g["target"]], custom_long_side=int(g["custom_long_side"]), auto_tune=g["auto_tune"],
        ai_strength=g["ai_strength"], grain=g["grain"],
        tile=TILE_OPTIONS[g["tile"]], half=g["half"].lower(), tta=TTA_OPTIONS[g["tta"]],
        scratches=g["scratches"], scratch_sens=g["scratch_sens"], jpeg_fix=g["jpeg_fix"], auto_levels=g["auto_levels"],
        colorize=g["colorize"], color_model=config.COLOR_MODELS[g["color_model"]], color_strength=g["color_strength"],
        faces=g["faces"], face_model=config.FACE_MODELS[g["face_model"]], face_fidelity=g["face_fidelity"],
        face_strength=g["face_strength"],
        denoise=g["denoise"], sharpen=g["sharpen"], clahe=g["clahe"], saturation=g["saturation"],
        remove_bg=g["remove_bg"], bg_model=config.BG_MODELS[g["bg_model"]], bg_mode=g["bg_mode"],
        bg_color=g["bg_color"], bg_feather=g["bg_feather"],
    )
