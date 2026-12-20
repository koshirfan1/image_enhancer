import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import background, restore  # noqa: E402


def _noise_img(h=64, w=96, seed=1):
    rng = np.random.default_rng(seed)
    base = np.full((h, w, 3), 120, np.uint8)
    return np.clip(base + rng.integers(-3, 4, base.shape), 0, 255).astype(np.uint8)


def test_noop_values():
    img = _noise_img()
    assert restore.reduce_jpeg_artifacts(img, 0) is img
    assert restore.auto_levels(img, 0) is img


def test_shapes_preserved():
    img = _noise_img()
    for out in (restore.reduce_jpeg_artifacts(img, 2), restore.auto_levels(img, 1.0),
                restore.remove_scratches(img, 0.5)):
        assert out.shape == img.shape and out.dtype == np.uint8


def test_auto_levels_expands_range():
    img = np.linspace(100, 140, 64 * 64, dtype=np.uint8).reshape(64, 64, 1).repeat(3, axis=2)
    out = restore.auto_levels(img, 1.0)
    assert int(out.max()) - int(out.min()) > int(img.max()) - int(img.min())


def test_scratch_removed():
    img = _noise_img(120, 120)
    img[:, 60] = 255  # bright vertical scratch
    out = restore.remove_scratches(img, 0.8)
    assert out[:, 60].mean() < 200


def test_background_composite_modes():
    img = np.full((10, 10, 3), 50, np.uint8)
    mask = np.zeros((10, 10), np.float32)
    mask[:, :5] = 1.0
    rgb, alpha = background.composite(img, mask, "Transparent")
    assert alpha is not None and alpha[:, :5].min() == 255 and alpha[:, 5:].max() == 0
    rgb, alpha = background.composite(img, mask, "White")
    assert alpha is None and (rgb[:, 5:] == 255).all() and (rgb[:, :5] == 50).all()
    rgb, _ = background.composite(img, mask, "Custom color", "#ff0000")
    assert tuple(rgb[0, 9]) == (255, 0, 0)
