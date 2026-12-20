"""Device detection and Real-ESRGAN model loading."""
import torch

from core.downloads import ensure_asset
from core.model import RRDBNet


def has_gpu() -> bool:
    return torch.cuda.is_available()


def get_device() -> torch.device:
    return torch.device("cuda" if has_gpu() else "cpu")


def device_info() -> str:
    if has_gpu():
        p = torch.cuda.get_device_properties(0)
        return f"GPU: {p.name} ({p.total_memory / 1024**3:.1f} GB VRAM)"
    return "CPU only (torch CUDA nahi mila, processing slow hogi)"


def load_model(progress_cb=None) -> RRDBNet:
    path = ensure_asset("esrgan", progress_cb)
    state = torch.load(path, map_location="cpu", weights_only=True)
    state = state.get("params_ema", state.get("params", state))
    model = RRDBNet()
    model.load_state_dict(state, strict=True)
    if has_gpu():
        torch.backends.cudnn.benchmark = True
    return model.eval().to(get_device())
