"""Background removal with U2-Net (ONNX), no rembg package needed."""
import cv2
import numpy as np

from core.downloads import ensure_asset

_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)
_SIZE = 320


class BackgroundRemover:
    def __init__(self, name="u2net", progress_cb=None):
        import onnxruntime as ort

        path = ensure_asset(name, progress_cb)
        avail = ort.get_available_providers()
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
        self.session = ort.InferenceSession(str(path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name

    def mask(self, img_rgb, feather=1.0):
        """Returns float mask HxW in 0..1 (1 = keep)."""
        h, w = img_rgb.shape[:2]
        x = cv2.resize(img_rgb, (_SIZE, _SIZE), interpolation=cv2.INTER_AREA).astype(np.float32)
        x = x / max(float(x.max()), 1e-6)
        x = ((x - _MEAN) / _STD).transpose(2, 0, 1)[None].astype(np.float32)
        pred = self.session.run(None, {self.input_name: x})[0][0, 0]
        pred = (pred - pred.min()) / max(float(pred.max() - pred.min()), 1e-6)
        m = cv2.resize(pred, (w, h), interpolation=cv2.INTER_CUBIC)
        m = np.clip((m - 0.5) * 1.6 + 0.5, 0, 1)  # crisper edges
        if feather > 0:
            m = cv2.GaussianBlur(m, (0, 0), feather)
        return m


def hex_to_rgb(color):
    color = color.lstrip("#")
    return tuple(int(color[i:i + 2], 16) for i in (0, 2, 4))


def composite(img_rgb, mask, mode="Transparent", color="#ffffff"):
    """Returns (rgb, alpha_uint8_or_None)."""
    if mask.shape[:2] != img_rgb.shape[:2]:
        mask = cv2.resize(mask, (img_rgb.shape[1], img_rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
    if mode == "Transparent":
        return img_rgb, (mask * 255).astype(np.uint8)
    bg = {"White": (255, 255, 255), "Black": (0, 0, 0)}.get(mode) or hex_to_rgb(color)
    bg_img = np.empty_like(img_rgb)
    bg_img[:] = bg
    m = mask[..., None]
    out = img_rgb.astype(np.float32) * m + bg_img.astype(np.float32) * (1 - m)
    return out.round().astype(np.uint8), None
