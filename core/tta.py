"""Self-ensemble (test-time augmentation): upscale flipped/rotated copies and average them.

n=1 off, n=4 flips, n=8 flips + transpose. About n times slower, slightly cleaner edges and fewer artifacts.
Pure numpy, the upscaler is passed in as a function.
"""
import numpy as np


def _transforms(n):
    flips = [(False, False), (True, False), (False, True), (True, True)]  # (horizontal, vertical)
    if n <= 1:
        return [(False, False, False)]
    out = [(h, v, False) for h, v in flips]
    if n >= 8:
        out += [(h, v, True) for h, v in flips]
    return out


def _apply(img, t):
    fh, fv, tr = t
    if tr:
        img = img.transpose(1, 0, 2)
    if fh:
        img = img[:, ::-1]
    if fv:
        img = img[::-1]
    return np.ascontiguousarray(img)


def _invert(img, t):
    fh, fv, tr = t
    if fv:
        img = img[::-1]
    if fh:
        img = img[:, ::-1]
    if tr:
        img = img.transpose(1, 0, 2)
    return np.ascontiguousarray(img)


def self_ensemble(upscale_fn, img_rgb, n=1, progress_cb=None):
    """upscale_fn(img, progress_cb) -> upscaled uint8 image."""
    ts = _transforms(n)
    if len(ts) == 1:
        return upscale_fn(img_rgb, progress_cb)

    total = None
    for i, t in enumerate(ts):
        cb = None
        if progress_cb:
            cb = lambda p, i=i: progress_cb((i + p) / len(ts))  # noqa: E731
        out = _invert(upscale_fn(_apply(img_rgb, t), cb), t)
        if total is None:
            total = out.astype(np.float32)
        else:
            total += out
    total /= len(ts)
    return np.clip(np.rint(total), 0, 255).astype(np.uint8)
