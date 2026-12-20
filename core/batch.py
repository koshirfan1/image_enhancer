"""Batch processing: many images -> one output folder (+ optional ZIP). UI-independent."""
import io
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import config
from core import pipeline

FORMATS = {"PNG": ("PNG", ".png"), "JPG": ("JPEG", ".jpg"), "WEBP": ("WEBP", ".webp")}


@dataclass
class Item:
    name: str
    ok: bool
    seconds: float = 0.0
    out_path: Optional[Path] = None
    out_size: str = ""
    error: str = ""


def list_images(folder):
    p = Path(folder).expanduser()
    if not p.is_dir():
        return []
    exts = {"." + e for e in config.SUPPORTED_TYPES}
    return sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in exts)


def unique_path(out_dir: Path, stem: str, ext: str) -> Path:
    path = out_dir / f"{stem}{ext}"
    n = 2
    while path.exists():
        path = out_dir / f"{stem}_{n}{ext}"
        n += 1
    return path


def save_image(pil_image, out_dir: Path, stem: str, fmt="PNG", quality=95) -> Path:
    fmt = fmt.upper()
    if fmt not in FORMATS:
        fmt = "PNG"
    if pil_image.mode == "RGBA" and fmt == "JPG":
        fmt = "PNG"  # JPG cannot store transparency
    pil_fmt, ext = FORMATS[fmt]
    out_dir.mkdir(parents=True, exist_ok=True)
    path = unique_path(out_dir, stem, ext)
    if pil_fmt == "PNG":
        pil_image.save(path, format="PNG")
    else:
        pil_image.convert("RGB").save(path, format=pil_fmt, quality=int(quality))
    return path


def run_batch(sources, settings, out_dir, fmt="PNG", quality=95, callback=None):
    """sources: list of (name, path_or_file). callback(index, total, name, frac, text).

    One failing file never stops the batch; its error is recorded in the Item.
    """
    out_dir = Path(out_dir)
    total = len(sources)
    items = []
    for i, (name, src) in enumerate(sources):
        t0 = time.time()
        stem = Path(name).stem + "_enhanced"

        def cb(frac, text, _i=i, _name=name):
            if callback:
                callback(_i, total, _name, frac, text)

        try:
            img, alpha = pipeline.load_image(src)
            res = pipeline.enhance(img, settings, alpha, progress_cb=cb)
            pil = pipeline.to_pil(res)
            path = save_image(pil, out_dir, stem, fmt, quality)
            items.append(Item(name, True, time.time() - t0, path, f"{pil.width} x {pil.height}"))
        except Exception as e:  # noqa: BLE001 - keep the batch going
            items.append(Item(name, False, time.time() - t0, error=str(e) or e.__class__.__name__))
    return items


def total_size_mb(items) -> float:
    return sum(i.out_path.stat().st_size for i in items if i.ok and i.out_path and i.out_path.exists()) / 1024**2


def make_zip(items) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        for i in items:
            if i.ok and i.out_path and i.out_path.exists():
                z.write(i.out_path, arcname=i.out_path.name)
    return buf.getvalue()
