"""Lazy, process-wide model cache (works inside and outside Streamlit)."""
_cache = {}


def get_esrgan(key="esrgan", progress_cb=None):
    name = f"sr:{key}"
    if name not in _cache:
        from core import weights, zoo
        if zoo.is_zoo(key):
            from core import zoo_model
            _cache[name] = zoo_model.load(key, weights.get_device(), progress_cb)
        else:
            _cache[name] = weights.load_model(key, progress_cb)
    return _cache[name]


def get_colorizer(key="ddcolor_int8", progress_cb=None):
    name = f"color:{key}"
    if name not in _cache:
        from core.colorize import Colorizer
        _cache[name] = Colorizer(key, progress_cb)
    return _cache[name]


def get_faces(model="gfpgan", progress_cb=None):
    name = f"faces:{model}"
    if name not in _cache:
        from core.faces import FaceRestorer
        _cache[name] = FaceRestorer(progress_cb, model)
    return _cache[name]


def get_background(name="u2net", progress_cb=None):
    key = f"bg:{name}"
    if key not in _cache:
        from core.background import BackgroundRemover
        _cache[key] = BackgroundRemover(name, progress_cb)
    return _cache[key]
