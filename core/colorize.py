"""DDColor (tiny) colorization via ONNX Runtime. Works on B&W, sepia and faded photos."""
import cv2
import numpy as np

from core.downloads import ensure_asset

_SIZE = 512


def _providers(ort):
    avail = ort.get_available_providers()
    return [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]


class Colorizer:
    def __init__(self, key="ddcolor_int8", progress_cb=None):
        import onnxruntime as ort

        path = ensure_asset(key, progress_cb)
        self.session = ort.InferenceSession(str(path), providers=_providers(ort))
        self.input_name = self.session.get_inputs()[0].name

    def colorize(self, img_rgb, strength=1.0):
        """RGB uint8 in -> RGB uint8 out. Keeps the original brightness (L) and predicts colour (a, b)."""
        h, w = img_rgb.shape[:2]
        rgb = img_rgb.astype(np.float32) / 255.0
        l_orig = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 0]

        # model input: grey image (L only) at 512x512, as RGB in 0..1
        small = cv2.resize(rgb, (_SIZE, _SIZE), interpolation=cv2.INTER_LINEAR)
        l_small = cv2.cvtColor(small, cv2.COLOR_RGB2LAB)[..., 0]
        grey_lab = np.dstack([l_small, np.zeros_like(l_small), np.zeros_like(l_small)])
        grey_rgb = cv2.cvtColor(grey_lab.astype(np.float32), cv2.COLOR_LAB2RGB)
        x = np.ascontiguousarray(grey_rgb.transpose(2, 0, 1)[None], dtype=np.float32)

        ab = self.session.run(None, {self.input_name: x})[0][0].transpose(1, 2, 0)  # 512x512x2
        ab = np.clip(ab * float(strength), -128, 127).astype(np.float32)
        ab = cv2.resize(ab, (w, h), interpolation=cv2.INTER_CUBIC)

        lab = np.dstack([l_orig, ab[..., 0], ab[..., 1]]).astype(np.float32)
        out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        return (np.clip(out, 0, 1) * 255.0).round().astype(np.uint8)
