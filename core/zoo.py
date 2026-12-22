"""Model zoo metadata: built-in + curated + local upscalers. Pure Python (no torch), so it is cheap to import.

Model keys used in Settings.sr_model:
    "esrgan" | "esrgan_anime" | "general_v3"   built-in (see core/weights.py)
    "zoo:<id>"                                  curated download (see CURATED)
    "local:<filename>"                          any file the user drops into models/zoo/
Loading the weights (needs torch + spandrel) lives in core/zoo_model.py.
"""
import re
from dataclasses import dataclass

import config
from core.downloads import download

LOCAL_EXTS = (".pth", ".safetensors", ".pt")
BUILTIN_SCALE = 4


@dataclass(frozen=True)
class ZooEntry:
    id: str
    label: str
    filename: str
    url: str
    scale: int
    size_mb: int
    min_bytes: int
    mem_factor: float      # how much bigger/smaller a tile fits in VRAM vs Real-ESRGAN (1.0)
    license: str
    note: str


_HF = "https://huggingface.co"
_GH = "https://github.com"

CURATED = {e.id: e for e in (
    ZooEntry("ultrasharp", "4x-UltraSharp [zoo]", "4x-UltraSharp.safetensors",
             f"{_HF}/Kim2091/UltraSharp/resolve/main/4x-UltraSharp.safetensors", 4, 67, 60_000_000, 1.0,
             "CC BY-NC-SA 4.0 (sirf non-commercial)", "Bohot sharp, photos aur art ke liye. Kabhi zyada 'crunchy'."),
    ZooEntry("swinir_real4", "SwinIR-M real-world x4 [zoo]", "003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth",
             f"{_GH}/JingyunLiang/SwinIR/releases/download/v0.0/003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth",
             4, 60, 15_000_000, 0.3, "Apache-2.0", "Transformer: natural, kam artifacts. Slow, GTX 1660 par tile chhota rakhein."),
    ZooEntry("swinir_real2", "SwinIR-M real-world x2 [zoo]", "003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x2_GAN.pth",
             f"{_GH}/JingyunLiang/SwinIR/releases/download/v0.0/003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x2_GAN.pth",
             2, 60, 15_000_000, 0.3, "Apache-2.0", "Native 2x, real-world photos. Slow."),
    ZooEntry("bsrgan", "BSRGAN x4 [zoo]", "BSRGAN.pth",
             f"{_GH}/cszn/KAIR/releases/download/v1.0/BSRGAN.pth", 4, 67, 50_000_000, 1.0,
             "KAIR repo ka license dekhein", "Blur/noise/JPEG ki mix-degradation wali purani photos ke liye."),
    ZooEntry("x2plus", "Real-ESRGAN x2plus [zoo]", "RealESRGAN_x2plus.pth",
             f"{_GH}/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth", 2, 67, 50_000_000, 1.0,
             "BSD-3-Clause", "Native 2x: 4x karke chhota karne se aksar saaf. 2x targets ke liye."),
)}


def local_files():
    """Model files the user dropped into models/zoo/, excluding the curated downloads."""
    curated_names = {e.filename for e in CURATED.values()}
    if not config.ZOO_DIR.is_dir():
        return []
    return sorted(f.name for f in config.ZOO_DIR.iterdir()
                  if f.is_file() and f.suffix.lower() in LOCAL_EXTS and f.name not in curated_names)


def choices() -> dict:
    """Dropdown label -> model key: built-in first, then curated, then local files."""
    out = dict(config.UPSCALE_MODELS)
    for e in CURATED.values():
        out[e.label] = f"zoo:{e.id}"
    for name in local_files():
        out[f"Local: {name}"] = f"local:{name}"
    return out


def label_for(key: str) -> str:
    for label, k in choices().items():
        if k == key:
            return label
    return str(key)


def is_zoo(key: str) -> bool:
    return str(key).startswith(("zoo:", "local:"))


def entry(key: str):
    return CURATED.get(key.split(":", 1)[1]) if str(key).startswith("zoo:") else None


def guess_scale(key: str) -> int:
    """Model scale without loading it: metadata for curated models, file-name hints for local ones."""
    if not is_zoo(key):
        return BUILTIN_SCALE
    e = entry(key)
    if e:
        return e.scale
    name = key.split(":", 1)[1].lower()
    m = re.search(r"(?<![0-9])([1-8])x(?![0-9])", name) or re.search(r"x([1-8])(?![0-9])", name)
    return int(m.group(1)) if m else BUILTIN_SCALE


def mem_factor(key: str) -> float:
    e = entry(key)
    if e:
        return e.mem_factor
    return 0.5 if is_zoo(key) else 1.0  # unknown local models: be careful with VRAM


def path_for(key: str):
    e = entry(key)
    if e:
        return config.ZOO_DIR / e.filename
    return config.ZOO_DIR / key.split(":", 1)[1]


def ensure_file(key: str, progress_cb=None):
    """Return the local path, downloading a curated model on first use."""
    e = entry(key)
    if e:
        return download(e.url, config.ZOO_DIR / e.filename, e.min_bytes, progress_cb)
    path = path_for(key)
    if not path.exists():
        raise FileNotFoundError(f"Model file nahi mili: {path}")
    return path
