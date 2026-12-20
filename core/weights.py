"""Device detection and super-resolution model loading (3 models)."""
import torch

import config
from core.downloads import ensure_asset
from core.model import RRDBNet, SRVGGNetCompact

# asset key -> (builder, mem_factor). mem_factor scales how big a tile fits in VRAM.
_BUILDERS = {
    "esrgan": (lambda: RRDBNet(num_block=23), 1.0),
    "esrgan_anime": (lambda: RRDBNet(num_block=6), 1.0),
    "general_v3": (lambda: SRVGGNetCompact(num_conv=32), 3.0),
}


def has_gpu() -> bool:
    return torch.cuda.is_available()


def get_device() -> torch.device:
    return torch.device("cuda" if has_gpu() else "cpu")


def device_info() -> str:
    if has_gpu():
        p = torch.cuda.get_device_properties(0)
        return f"GPU: {p.name} ({p.total_memory / 1024**3:.1f} GB VRAM)"
    return "CPU only (torch CUDA nahi mila, processing slow hogi)"


def model_label(key: str) -> str:
    for label, k in config.UPSCALE_MODELS.items():
        if k == key:
            return label
    return key


def load_model(key="esrgan", progress_cb=None):
    if key not in _BUILDERS:
        raise ValueError(f"Unknown model: {key}")
    path = ensure_asset(key, progress_cb)
    build, mem_factor = _BUILDERS[key]
    state = torch.load(path, map_location="cpu", weights_only=True)
    state = state.get("params_ema", state.get("params", state))
    model = build()
    model.load_state_dict(state, strict=True)
    model.mem_factor = mem_factor
    if has_gpu():
        torch.backends.cudnn.benchmark = True
    return model.eval().to(get_device())
