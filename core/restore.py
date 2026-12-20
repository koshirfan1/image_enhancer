"""Old / damaged photo restoration. RGB uint8 in, RGB uint8 out. No torch needed."""
import cv2
import numpy as np


def reduce_jpeg_artifacts(img_rgb, strength):
    """strength 0..3. Smooths blocking/ringing, chroma blocks hardest."""
    if strength <= 0:
        return img_rgb
    ycc = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2YCrCb)
    y, cr, cb = cv2.split(ycc)
    y = cv2.bilateralFilter(y, 5, 8 * strength, 2 + strength)
    sig = 0.7 * strength
    cr = cv2.bilateralFilter(cv2.GaussianBlur(cr, (0, 0), sig), 7, 14 * strength, 5)
    cb = cv2.bilateralFilter(cv2.GaussianBlur(cb, (0, 0), sig), 7, 14 * strength, 5)
    return cv2.cvtColor(cv2.merge((y, cr, cb)), cv2.COLOR_YCrCb2RGB)


def detect_scratch_mask(img_rgb, sensitivity):
    """Thin, elongated (vertical/horizontal) bright or dark lines -> uint8 mask."""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    diff = cv2.absdiff(gray, cv2.medianBlur(gray, 5))
    thr = int(np.interp(np.clip(sensitivity, 0, 1), [0, 1], [45, 12]))
    m = (diff > thr).astype(np.uint8) * 255

    keep = np.zeros_like(m)
    length = max(11, int(min(gray.shape) * 0.012))
    for size in ((1, length), (length, 1)):
        ker = cv2.getStructuringElement(cv2.MORPH_RECT, size)
        keep = cv2.bitwise_or(keep, cv2.morphologyEx(m, cv2.MORPH_OPEN, ker))
    return cv2.dilate(keep, np.ones((3, 3), np.uint8), iterations=1)


def remove_scratches(img_rgb, sensitivity=0.5):
    mask = detect_scratch_mask(img_rgb, sensitivity)
    if not mask.any():
        return img_rgb
    return cv2.inpaint(img_rgb, mask, 3, cv2.INPAINT_TELEA)


def auto_levels(img_rgb, strength=1.0, clip_percent=0.5):
    """Per-channel contrast stretch: fixes faded photos and colour casts. strength 0..1."""
    if strength <= 0:
        return img_rgb
    out = np.empty_like(img_rgb)
    for c in range(3):
        ch = img_rgb[..., c].astype(np.float32)
        lo, hi = np.percentile(ch, [clip_percent, 100 - clip_percent])
        if hi - lo < 1:
            out[..., c] = img_rgb[..., c]
            continue
        out[..., c] = np.clip((ch - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)
    if strength >= 1:
        return out
    return cv2.addWeighted(out, strength, img_rgb, 1 - strength, 0)
