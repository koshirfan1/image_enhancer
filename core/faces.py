"""Face restoration: YuNet detection + 5-point alignment + GFPGAN v1.4 or CodeFormer (ONNX).

Note: CodeFormer's license (S-Lab 1.0) allows non-commercial use only.
"""
import cv2
import numpy as np

from core.downloads import ensure_asset

# FFHQ 512 alignment template (left eye, right eye, nose, left mouth, right mouth)
_TEMPLATE = np.array(
    [[0.37691676, 0.46864664], [0.62285697, 0.46912813], [0.50123859, 0.61331904],
     [0.39308822, 0.72541100], [0.61150205, 0.72490465]], dtype=np.float32,
) * 512.0
_SIZE = 512
_DETECT_MAX_SIDE = 1280


def _make_mask():
    m = np.zeros((_SIZE, _SIZE), np.float32)
    m[32:-32, 32:-32] = 1.0
    return cv2.GaussianBlur(m, (0, 0), 24)


_MASK = _make_mask()


class FaceRestorer:
    def __init__(self, progress_cb=None, model="gfpgan"):
        import onnxruntime as ort

        weights = ensure_asset(model, progress_cb)
        yunet = ensure_asset("yunet")
        avail = ort.get_available_providers()
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
        self.session = ort.InferenceSession(str(weights), providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.provider = self.session.get_providers()[0]
        self.detector = cv2.FaceDetectorYN.create(str(yunet), "", (320, 320), 0.6, 0.3, 5000)

    def _detect(self, img_rgb):
        h, w = img_rgb.shape[:2]
        scale = min(1.0, _DETECT_MAX_SIDE / max(h, w))
        small = cv2.resize(img_rgb, (int(w * scale), int(h * scale))) if scale < 1 else img_rgb
        bgr = cv2.cvtColor(small, cv2.COLOR_RGB2BGR)
        self.detector.setInputSize((bgr.shape[1], bgr.shape[0]))
        _, faces = self.detector.detect(bgr)
        if faces is None:
            return []
        return [f[4:14].reshape(5, 2) / scale for f in faces]

    def _feed(self, x, fidelity):
        """GFPGAN takes only the image; CodeFormer also takes a 'weight' (fidelity) input."""
        feed = {self.input_name: x}
        for inp in self.session.get_inputs()[1:]:
            dtype = np.float64 if "double" in inp.type else np.float32
            feed[inp.name] = np.array([fidelity], dtype=dtype)
        return feed

    def _enhance_crop(self, crop_rgb, fidelity=0.7):
        x = crop_rgb.astype(np.float32) / 255.0
        x = ((x - 0.5) / 0.5).transpose(2, 0, 1)[None].astype(np.float32)
        y = self.session.run(None, self._feed(x, fidelity))[0][0]
        y = (np.clip(y, -1, 1) + 1) / 2
        return (y.transpose(1, 2, 0) * 255.0).round().astype(np.uint8)

    def restore(self, img_rgb, strength=0.8, fidelity=0.7):
        """Returns (image, number_of_faces_restored)."""
        faces = self._detect(img_rgb)
        if not faces:
            return img_rgb, 0

        h, w = img_rgb.shape[:2]
        out = img_rgb.astype(np.float32)
        count = 0
        for pts in faces:
            M, _ = cv2.estimateAffinePartial2D(pts.astype(np.float32), _TEMPLATE, method=cv2.LMEDS)
            if M is None:
                continue
            crop = cv2.warpAffine(img_rgb, M, (_SIZE, _SIZE), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REPLICATE)
            fixed = self._enhance_crop(crop, fidelity)
            if strength < 1.0:
                fixed = cv2.addWeighted(fixed, strength, crop, 1.0 - strength, 0)

            IM = cv2.invertAffineTransform(M)
            back = cv2.warpAffine(fixed, IM, (w, h), flags=cv2.INTER_LINEAR).astype(np.float32)
            mask = cv2.warpAffine(_MASK, IM, (w, h), flags=cv2.INTER_LINEAR)[..., None]
            out = out * (1.0 - mask) + back * mask
            count += 1

        return np.clip(out, 0, 255).astype(np.uint8), count
