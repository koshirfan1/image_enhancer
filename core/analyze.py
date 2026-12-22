"""Cheap image analysis: UI hints and the HD Scaler's auto-tune. Heuristics only."""
from dataclasses import dataclass

import cv2
import numpy as np

import config


def is_grayscale(img_rgb, threshold=8.0) -> bool:
    """True for black & white, sepia-ish or very desaturated photos (tiny colour spread per pixel)."""
    small = img_rgb[:: max(1, img_rgb.shape[0] // 256), :: max(1, img_rgb.shape[1] // 256)].astype(np.int16)
    chroma = small.max(axis=2) - small.min(axis=2)
    return float(chroma.mean()) < threshold and float(np.percentile(chroma, 95)) < threshold * 3


def looks_like_illustration(img_rgb) -> bool:
    """True for flat-colour art (anime, cartoons, logos): few colours and mostly flat regions."""
    if is_grayscale(img_rgb):
        return False
    h, w = img_rgb.shape[:2]
    scale = 256 / max(h, w)
    small = cv2.resize(img_rgb, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA) \
        if scale < 1 else img_rgb

    q = (small >> 3).reshape(-1, 3).astype(np.int32)  # 32 levels per channel
    unique = len(np.unique(q[:, 0] * 1024 + q[:, 1] * 32 + q[:, 2]))
    colors_ratio = unique / q.shape[0]

    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    grad = cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    flat_ratio = float((grad < 8).mean())

    return flat_ratio > 0.75 and colors_ratio < 0.02


def _center_crop_gray(img_rgb, size=768):
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = gray.shape
    y0, x0 = max(0, (h - size) // 2), max(0, (w - size) // 2)
    return gray[y0:y0 + size, x0:x0 + size]  # no resizing: resizing would hide the noise


def estimate_noise(img_rgb) -> float:
    """Noise sigma (0-255 scale) with Immerkaer's fast method. Textured photos read slightly high."""
    gray = _center_crop_gray(img_rgb)
    h, w = gray.shape
    if h < 8 or w < 8:
        return 0.0
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    conv = cv2.filter2D(gray, cv2.CV_32F, kernel)[1:-1, 1:-1]
    return float(np.sqrt(np.pi / 2.0) * np.abs(conv).sum() / (6.0 * (h - 2) * (w - 2)))


def estimate_blockiness(img_rgb) -> float:
    """~1.0 = no JPEG blocking. Higher = visible 8x8 block edges (any crop offset is detected)."""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    if gray.shape[1] < 64:
        return 1.0
    d = np.abs(np.diff(gray, axis=1))
    per_phase = [float(d[:, p::8].mean()) for p in range(8)]
    mean_all = float(np.mean(per_phase))
    if mean_all < 0.5:  # nearly flat image: nothing to judge
        return 1.0
    base = max(float(np.median(per_phase)), 0.1 * mean_all)  # floor: avoids /0 when only block edges differ
    return max(per_phase) / base


@dataclass
class Profile:
    sr_model: str = "esrgan"
    denoise: int = 0
    jpeg_fix: int = 0
    kind: str = "photo"
    summary: str = ""


def recommend(img_rgb) -> Profile:
    """Pick upscale model + pre-cleaning for this image (used by the HD Scaler's Auto-tune)."""
    h, w = img_rgb.shape[:2]
    grey = is_grayscale(img_rgb)
    art = looks_like_illustration(img_rgb)
    sigma = estimate_noise(img_rgb)
    block = estimate_blockiness(img_rgb)

    kind = "illustration" if art else ("black&white photo" if grey else "photo")
    sr_model = "esrgan_anime" if art else "esrgan"

    denoise = 0
    if not art:
        for limit, strength in ((2.0, 0), (4.0, 2), (8.0, 4), (14.0, 7)):
            if sigma < limit:
                denoise = strength
                break
        else:
            denoise = 10
    jpeg_fix = 2 if block > 1.25 else (1 if block > 1.1 else 0)

    label = next((k for k, v in config.UPSCALE_MODELS.items() if v == sr_model), sr_model)
    parts = [f"Auto-tune: {kind}", f"model {label}", f"noise {sigma:.1f} -> denoise {denoise}",
             f"JPEG blocks {block:.2f} -> fix {jpeg_fix}"]
    if max(h, w) < 300:
        parts.append("image bohot chhoti hai, nateeja kuch 'painted' lag sakta hai")
    return Profile(sr_model, denoise, jpeg_fix, kind, ", ".join(parts))
