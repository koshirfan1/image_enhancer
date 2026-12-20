"""Cheap image analysis used for hints in the UI. Heuristic only, never changes settings by itself."""
import cv2
import numpy as np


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
