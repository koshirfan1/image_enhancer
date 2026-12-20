"""Lazy, process-wide model cache (works inside and outside Streamlit)."""
_cache = {}


def get_esrgan(progress_cb=None):
    if "esrgan" not in _cache:
        from core import weights
        _cache["esrgan"] = weights.load_model(progress_cb)
    return _cache["esrgan"]


def get_faces(progress_cb=None):
    if "faces" not in _cache:
        from core.faces import FaceRestorer
        _cache["faces"] = FaceRestorer(progress_cb)
    return _cache["faces"]


def get_background(name="u2net", progress_cb=None):
    key = f"bg:{name}"
    if key not in _cache:
        from core.background import BackgroundRemover
        _cache[key] = BackgroundRemover(name, progress_cb)
    return _cache[key]
