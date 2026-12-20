"""Tiled AI upscaling, tuned for speed on small GPUs.

- tile=-1 -> picked automatically from free VRAM
- half="auto" -> FP16 on CUDA; falls back to FP32 if FP16 produces NaN/inf
- CUDA out-of-memory -> tile is halved and the run is retried automatically
"""
import copy

import cv2
import torch

import config


class _HalfFailure(Exception):
    pass


def auto_tile(use_half: bool, factor: float = 1.0) -> int:
    if not torch.cuda.is_available():
        return 256
    free, _ = torch.cuda.mem_get_info()
    budget = (free / 1024**3) * (2.0 if use_half else 1.0) * factor  # fp32-equivalent GB
    if budget >= 9.0:
        return 768
    if budget >= 5.0:
        return 512
    if budget >= 3.0:
        return 384
    if budget >= 1.8:
        return 256
    return 128


def _half_copy(model):
    if not hasattr(model, "_half_copy"):
        model._half_copy = copy.deepcopy(model).half()
    return model._half_copy


@torch.inference_mode()
def _run_tiles(img_rgb, model, device, tile, pad, use_half, progress_cb):
    s = config.MODEL_SCALE
    t = torch.from_numpy(img_rgb).permute(2, 0, 1).float().div(255.0).unsqueeze(0)
    h, w = t.shape[2], t.shape[3]

    def run(x):
        x = x.to(device)
        if use_half:
            x = x.half()
        r = model(x).float()
        if use_half and not torch.isfinite(r).all():
            raise _HalfFailure()
        return r.clamp_(0, 1).cpu()

    if tile <= 0 or (h <= tile and w <= tile):
        out = run(t)
        if progress_cb:
            progress_cb(1.0)
    else:
        out = torch.zeros(1, 3, h * s, w * s)
        ys, xs = list(range(0, h, tile)), list(range(0, w, tile))
        total, done = len(ys) * len(xs), 0
        for y in ys:
            for x in xs:
                y1, x1 = min(y + tile, h), min(x + tile, w)
                yp0, yp1 = max(y - pad, 0), min(y1 + pad, h)
                xp0, xp1 = max(x - pad, 0), min(x1 + pad, w)
                res = run(t[:, :, yp0:yp1, xp0:xp1])
                oy0, ox0 = (y - yp0) * s, (x - xp0) * s
                out[:, :, y * s:y1 * s, x * s:x1 * s] = res[
                    :, :, oy0:oy0 + (y1 - y) * s, ox0:ox0 + (x1 - x) * s
                ]
                done += 1
                if progress_cb:
                    progress_cb(done / total)

    return out.squeeze(0).permute(1, 2, 0).mul(255.0).round().byte().numpy()


def ai_upscale(img_rgb, model, tile=-1, pad=12, half="auto", progress_cb=None):
    """HxWx3 uint8 RGB -> (4H)x(4W)x3 uint8 RGB.

    tile: -1 auto, 0 whole image, else tile size.
    half: "auto" | "on" | "off".
    """
    device = next(model.parameters()).device
    on_cuda = device.type == "cuda"
    use_half = on_cuda and half in ("auto", "on")
    factor = getattr(model, "mem_factor", 1.0)
    cur_tile = auto_tile(use_half, factor) if tile < 0 else tile

    while True:
        try:
            m = _half_copy(model) if use_half else model
            return _run_tiles(img_rgb, m, device, cur_tile, pad, use_half, progress_cb)
        except _HalfFailure:
            use_half = False  # FP16 gave NaN on this GPU -> use FP32
            if tile < 0:
                cur_tile = auto_tile(False, factor)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            nxt = cur_tile // 2 if cur_tile > 0 else 512
            if nxt < 64:
                raise
            cur_tile = nxt
        finally:
            if on_cuda:
                torch.cuda.empty_cache()


def resize_to_scale(img_rgb, orig_hw, scale):
    """Resize the 4x result so the total scale equals `scale` (2, 3 or 4)."""
    h, w = orig_hw
    th, tw = int(round(h * scale)), int(round(w * scale))
    if img_rgb.shape[0] == th and img_rgb.shape[1] == tw:
        return img_rgb
    interp = cv2.INTER_AREA if scale < config.MODEL_SCALE else cv2.INTER_LANCZOS4
    return cv2.resize(img_rgb, (tw, th), interpolation=interp)
