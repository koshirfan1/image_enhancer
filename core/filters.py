"""Classic image filters. All take and return RGB uint8 arrays. No torch needed."""
import cv2
import numpy as np


def denoise(img_rgb, strength):
    if strength <= 0:
        return img_rgb
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    out = cv2.fastNlMeansDenoisingColored(bgr, None, strength, strength, 7, 21)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def sharpen(img_rgb, amount, radius=1.2, threshold=2.0):
    """Unsharp mask on brightness only (no colour fringes). `threshold` skips tiny differences,
    so noise and flat areas are not amplified."""
    if amount <= 0:
        return img_rgb
    ycc = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2YCrCb)
    y = ycc[..., 0].astype(np.float32)
    diff = y - cv2.GaussianBlur(y, (0, 0), radius)
    diff[np.abs(diff) < threshold] = 0.0
    ycc[..., 0] = np.clip(y + amount * diff, 0, 255).astype(np.uint8)
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)


def blend(ai_rgb, base_rgb, strength):
    """strength 1 = pure AI result, 0 = plain (Lanczos) upscale. Lower it if AI looks plastic/painted."""
    if strength >= 0.999:
        return ai_rgb
    strength = max(0.0, float(strength))
    return cv2.addWeighted(ai_rgb, strength, base_rgb, 1.0 - strength, 0)


def add_grain(img_rgb, amount, seed=7):
    """Subtle luminance film grain, 0..1. Hides the too-smooth AI look. Deterministic for a given size."""
    if amount <= 0:
        return img_rgb
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, 6.0 * float(amount), img_rgb.shape[:2]).astype(np.float32)
    # grain is softer in deep shadows and highlights
    luma = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    noise *= 4.0 * luma * (1.0 - luma) * 0.8 + 0.2
    out = img_rgb.astype(np.float32) + noise[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def local_contrast(img_rgb, clip):
    if clip <= 0:
        return img_rgb
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB)


def saturation(img_rgb, factor):
    if abs(factor - 1.0) < 1e-3:
        return img_rgb
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * factor, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
