"""Tiled AI upscaling with feathered (seam-free) blending, tuned for speed on small GPUs.

- tile=-1  -> picked automatically from free VRAM
- tiles overlap and are cross-faded with linear ramps, so no visible seams
- half="auto" -> FP16 on CUDA; falls back to FP32 if FP16 produces NaN/inf
- CUDA out-of-memory -> tile is halved and the run is retried automatically
"""
import copy

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import config

OVERLAP = 32  # input pixels shared by neighbouring tiles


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


def _starts(length: int, tile: int, step: int):
    """Tile start positions that cover [0, length) with overlap; the last tile is flush with the edge."""
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile, step))
    starts.append(length - tile)
    return starts


def _ramp(n_out: int, ramp_len: int, left: bool, right: bool) -> np.ndarray:
    """1-D blend weights for one tile edge-to-edge (output pixels). Border sides stay at 1."""
    w = np.ones(n_out, np.float32)
    ramp_len = min(ramp_len, n_out // 2)
    if ramp_len > 0:
        up = (np.arange(ramp_len, dtype=np.float32) + 1.0) / (ramp_len + 1.0)
        if left:
            w[:ramp_len] = up
        if right:
            w[n_out - ramp_len:] = up[::-1]
    return w


def _pad_input(x, multiple: int, min_size: int, square: bool):
    """Pad a BCHW tensor (bottom/right) to the model's size rules. Output is cropped afterwards."""
    h, w = x.shape[2:]
    th, tw = max(h, min_size), max(w, min_size)
    if square:
        th = tw = max(th, tw)
    th, tw = -(-th // multiple) * multiple, -(-tw // multiple) * multiple
    ph, pw = th - h, tw - w
    if not (ph or pw):
        return x
    mode = "reflect" if ph < h and pw < w else "replicate"
    return F.pad(x, (0, pw, 0, ph), mode=mode)


@torch.inference_mode()
def _run_tiles(img_rgb, model, device, tile, use_half, progress_cb, s, rules):
    t = torch.from_numpy(img_rgb).permute(2, 0, 1).float().div(255.0).unsqueeze(0)
    h, w = t.shape[2], t.shape[3]

    def run(x):
        th, tw = x.shape[2] * s, x.shape[3] * s
        x = _pad_input(x.to(device), *rules)
        if use_half:
            x = x.half()
        r = model(x).float()[:, :, :th, :tw]
        if use_half and not torch.isfinite(r).all():
            raise _HalfFailure()
        return r.clamp_(0, 1).cpu()

    if tile <= 0 or (h <= tile and w <= tile):
        out = run(t)
        if progress_cb:
            progress_cb(1.0)
        return out.squeeze(0).permute(1, 2, 0).mul(255.0).round().byte().numpy()

    overlap = max(4, min(OVERLAP, tile // 4))
    step = tile - overlap
    ys, xs = _starts(h, tile, step), _starts(w, tile, step)
    acc = torch.zeros(3, h * s, w * s)
    wsum = torch.zeros(h * s, w * s)
    total, done = len(ys) * len(xs), 0

    for y0 in ys:
        y1 = min(y0 + tile, h)
        wy = _ramp((y1 - y0) * s, overlap * s, left=y0 > 0, right=y1 < h)
        for x0 in xs:
            x1 = min(x0 + tile, w)
            wx = _ramp((x1 - x0) * s, overlap * s, left=x0 > 0, right=x1 < w)
            res = run(t[:, :, y0:y1, x0:x1])[0]
            weight = torch.from_numpy(np.outer(wy, wx))
            acc[:, y0 * s:y1 * s, x0 * s:x1 * s] += res * weight
            wsum[y0 * s:y1 * s, x0 * s:x1 * s] += weight
            done += 1
            if progress_cb:
                progress_cb(done / total)

    out = acc / wsum.clamp_min(1e-6)
    return out.permute(1, 2, 0).mul(255.0).round().clamp_(0, 255).byte().numpy()


def ai_upscale(img_rgb, model, tile=-1, half="auto", progress_cb=None):
    """HxWx3 uint8 RGB -> (sH)x(sW)x3 uint8 RGB, where s is the model's scale (model.scale, default 4).

    tile: -1 auto, 0 whole image, else tile size.
    half: "auto" | "on" | "off".
    """
    device = next(model.parameters()).device
    on_cuda = device.type == "cuda"
    use_half = on_cuda and half in ("auto", "on") and getattr(model, "supports_half", True)
    scale = int(getattr(model, "scale", config.MODEL_SCALE))
    rules = (getattr(model, "multiple_of", 1), getattr(model, "min_size", 0), getattr(model, "square", False))
    factor = getattr(model, "mem_factor", 1.0)
    cur_tile = auto_tile(use_half, factor) if tile < 0 else tile

    while True:
        try:
            m = _half_copy(model) if use_half else model
            return _run_tiles(img_rgb, m, device, cur_tile, use_half, progress_cb, scale, rules)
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


def resize_to(img_rgb, size):
    """Exact (width, height) resize: area for shrinking (clean), Lanczos for growing."""
    tw, th = int(size[0]), int(size[1])
    h, w = img_rgb.shape[:2]
    if (w, h) == (tw, th):
        return img_rgb
    interp = cv2.INTER_AREA if tw * th < w * h else cv2.INTER_LANCZOS4
    return cv2.resize(img_rgb, (tw, th), interpolation=interp)


def resize_to_scale(img_rgb, orig_hw, scale):
    """Resize the 4x result so the total scale equals `scale` (2, 3 or 4)."""
    h, w = orig_hw
    return resize_to(img_rgb, (round(w * scale), round(h * scale)))
