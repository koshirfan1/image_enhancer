"""Model benchmark: same crop through several upscalers -> time, optional PSNR/SSIM, labelled sheet.

Two modes:
  visual    : crop the input and upscale it 4x (no numbers except time)
  reference : take a sharp crop as ground truth, shrink it 4x, upscale, compare with the original
"""
import time
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SCALE = 4
BASELINE = "Lanczos (bina AI)"


@dataclass
class Result:
    name: str
    image: Optional[np.ndarray] = None
    seconds: float = 0.0
    psnr: Optional[float] = None
    ssim: Optional[float] = None
    error: str = ""


def _luma(img):
    return cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb)[..., 0].astype(np.float64)


def psnr(a, b) -> float:
    mse = float(np.mean((_luma(a) - _luma(b)) ** 2))
    return float("inf") if mse == 0 else float(10 * np.log10(255.0**2 / mse))


def ssim(a, b) -> float:
    x, y = _luma(a), _luma(b)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    blur = lambda m: cv2.GaussianBlur(m, (11, 11), 1.5)  # noqa: E731
    mx, my = blur(x), blur(y)
    vx, vy = blur(x * x) - mx * mx, blur(y * y) - my * my
    cov = blur(x * y) - mx * my
    s = ((2 * mx * my + c1) * (2 * cov + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))
    return float(s.mean())


def center_crop(img, size):
    h, w = img.shape[:2]
    ch, cw = min(size, h), min(size, w)
    y, x = (h - ch) // 2, (w - cw) // 2
    return img[y:y + ch, x:x + cw].copy()


def prepare(img, crop=192, reference=False):
    """Returns (low_res_input, ground_truth_or_None)."""
    if not reference:
        return center_crop(img, crop), None
    truth = center_crop(img, crop * SCALE)
    h, w = truth.shape[0] // SCALE * SCALE, truth.shape[1] // SCALE * SCALE
    if min(h, w) < 32 * SCALE:
        raise ValueError("Reference mode ke liye kam az kam 128 x 128 px image chahiye")
    truth = truth[:h, :w]
    low = cv2.resize(truth, (w // SCALE, h // SCALE), interpolation=cv2.INTER_AREA)
    return low, truth


def default_upscaler(key, low):
    from core import registry
    from core.upscaler import ai_upscale

    return ai_upscale(low, registry.get_esrgan(key))


def run(img, models, crop=192, reference=False, upscale_fn=default_upscaler, loader=None, progress_cb=None):
    """models: {label: key}. One failing model never stops the others. Load time is not counted."""
    low, truth = prepare(img, crop, reference)
    size = (low.shape[1] * SCALE, low.shape[0] * SCALE)

    results = [Result(BASELINE, cv2.resize(low, size, interpolation=cv2.INTER_LANCZOS4))]
    for i, (label, key) in enumerate(models.items()):
        if progress_cb:
            progress_cb(i / len(models), label)
        try:
            if loader:
                loader(key)
            t0 = time.perf_counter()
            out = upscale_fn(key, low)
            seconds = time.perf_counter() - t0
            if (out.shape[1], out.shape[0]) != size:  # 1x / 2x models
                out = cv2.resize(out, size, interpolation=cv2.INTER_LANCZOS4)
            results.append(Result(label, out, seconds))
        except Exception as e:  # noqa: BLE001 - keep going
            results.append(Result(label, error=str(e) or e.__class__.__name__))

    if truth is not None:
        for r in results:
            if r.image is not None:
                r.psnr, r.ssim = psnr(r.image, truth), ssim(r.image, truth)
        results.append(Result("Original (asal)", truth))
    return results


def contact_sheet(results, cols=3) -> Image.Image:
    """Labelled grid of all successful results."""
    good = [r for r in results if r.image is not None]
    if not good:
        raise ValueError("Koi bhi result nahi bana")
    h, w = good[0].image.shape[:2]
    bar, gap = 28, 6
    cols = max(1, min(cols, len(good)))
    rows = (len(good) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * w + (cols - 1) * gap, rows * (h + bar) + (rows - 1) * gap), (25, 25, 25))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=16)
    for i, r in enumerate(good):
        x, y = (i % cols) * (w + gap), (i // cols) * (h + bar + gap)
        text = r.name.replace(" [zoo]", "")
        if r.psnr is not None:
            text += f"  {r.psnr:.2f} dB / {r.ssim:.3f}"
        elif r.seconds:
            text += f"  {r.seconds:.1f}s"
        draw.text((x + 6, y + 5), text, fill=(255, 255, 255), font=font)
        sheet.paste(Image.fromarray(r.image), (x, y + bar))
    return sheet
