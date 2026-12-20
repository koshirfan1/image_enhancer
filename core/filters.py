"""Classic image filters. All take and return RGB uint8 arrays. No torch needed."""
import cv2
import numpy as np


def denoise(img_rgb, strength):
    if strength <= 0:
        return img_rgb
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    out = cv2.fastNlMeansDenoisingColored(bgr, None, strength, strength, 7, 21)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def sharpen(img_rgb, amount):
    if amount <= 0:
        return img_rgb
    blur = cv2.GaussianBlur(img_rgb, (0, 0), 1.2)
    return cv2.addWeighted(img_rgb, 1.0 + amount, blur, -amount, 0)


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
