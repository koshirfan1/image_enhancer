import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
from core import analyze, filters, target  # noqa: E402
from core.pipeline import Settings  # noqa: E402


# ---------------------------------------------------------------- target planning
def _plan(h, w, **kw):
    return target.plan(h, w, Settings(**kw))


def test_scale_mode_is_single_pass_exact():
    p = _plan(100, 200, target="scale", scale=3)
    assert p.sizes == [(600, 300)] and p.passes == 1 and p.factor == 3.0


def test_4k_from_quarter_size_is_one_pass_exact():
    p = _plan(540, 960, target="4k")
    assert p.out_size == (3840, 2160) and p.passes == 1 and p.factor == pytest.approx(4.0)


def test_big_factor_uses_two_gentler_passes():
    p = _plan(270, 480, target="4k")  # 8x
    assert p.passes == 2 and p.out_size == (3840, 2160)
    first, last = p.sizes
    assert 480 < first[0] < 3840 and first[0] < last[0]
    assert first[0] / 480 == pytest.approx(8 ** 0.5, rel=0.01)  # equal steps, each < 4x


def test_portrait_uses_long_side():
    p = _plan(960, 540, target="hd")  # portrait: height is the long side
    assert p.out_size == (1080, 1920)
    assert _plan(2000, 1000, target="hd").passes == 0  # long side 2000 is already > 1920


def test_already_big_enough_skips_ai():
    p = _plan(3000, 4000, target="4k")
    assert p.passes == 0 and "skip" in p.note


def test_factor_is_capped_at_16x():
    p = _plan(100, 100, target="8k")  # would be 76.8x
    assert p.out_size == (1600, 1600) and p.passes == 2 and p.note


def test_custom_long_side_and_no_ai():
    assert _plan(500, 1000, target="custom", custom_long_side=2500).out_size == (2500, 1250)
    assert _plan(500, 1000, use_ai=False, target="4k").passes == 0


def test_passes_never_exceed_4x_each():
    for h, w in ((300, 300), (100, 400), (1000, 1000), (50, 80)):
        p = _plan(h, w, target="8k")
        prev = w
        for size in p.sizes:
            assert size[0] / prev <= 4.0 + 1e-6
            prev = size[0]


# ---------------------------------------------------------------- filters
def _colour_img():
    rng = np.random.default_rng(3)
    img = np.zeros((64, 64, 3), np.uint8)
    img[:, :32] = (200, 40, 40)
    img[:, 32:] = (40, 40, 200)
    img[20:40, 20:44] = (240, 240, 60)
    return np.clip(img.astype(int) + rng.integers(-2, 3, img.shape), 0, 255).astype(np.uint8)


def test_sharpen_noop_and_shape():
    img = _colour_img()
    assert filters.sharpen(img, 0) is img
    out = filters.sharpen(img, 0.8)
    assert out.shape == img.shape and out.dtype == np.uint8


def test_sharpen_changes_brightness_not_colour():
    img = _colour_img()
    out = filters.sharpen(img, 1.0)
    a, b = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb), cv2.cvtColor(out, cv2.COLOR_RGB2YCrCb)
    assert np.abs(a[..., 1:].astype(int) - b[..., 1:].astype(int)).mean() < 1.5  # chroma ~unchanged
    assert np.abs(a[..., 0].astype(int) - b[..., 0].astype(int)).max() > 5       # luma sharpened


def test_sharpen_ignores_tiny_noise():
    rng = np.random.default_rng(0)
    flat = np.clip(120 + rng.integers(-1, 2, (48, 48, 3)), 0, 255).astype(np.uint8)  # +-1 noise
    out = filters.sharpen(flat, 1.5, threshold=2.0)
    assert np.abs(out.astype(int) - flat.astype(int)).max() <= 2


def test_blend_extremes():
    ai = np.full((8, 8, 3), 200, np.uint8)
    base = np.full((8, 8, 3), 100, np.uint8)
    assert filters.blend(ai, base, 1.0) is ai
    assert filters.blend(ai, base, 0.0).mean() == 100
    assert filters.blend(ai, base, 0.5).mean() == 150


def test_grain_deterministic_and_subtle():
    img = np.full((64, 64, 3), 128, np.uint8)
    assert filters.add_grain(img, 0) is img
    a, b = filters.add_grain(img, 0.5), filters.add_grain(img, 0.5)
    assert np.array_equal(a, b)
    assert 0 < np.abs(a.astype(int) - 128).mean() < 10
    assert abs(float(a.mean()) - 128) < 1.5  # brightness preserved


# ---------------------------------------------------------------- analysis / auto-tune
def test_noise_estimate_orders_clean_vs_noisy():
    rng = np.random.default_rng(1)
    clean = np.full((200, 200, 3), 120, np.uint8)
    noisy = np.clip(120 + rng.normal(0, 12, clean.shape), 0, 255).astype(np.uint8)
    assert analyze.estimate_noise(clean) < 1.0
    # noise is added per RGB channel, so the grayscale sigma is 12 * sqrt(.299^2 + .587^2 + .114^2) ~= 8.0
    assert 6.5 < analyze.estimate_noise(noisy) < 9.5


def test_blockiness_detects_8x8_blocks_at_any_offset():
    rng = np.random.default_rng(2)
    blocks = rng.integers(60, 200, (16, 16), dtype=np.uint8).repeat(8, axis=0).repeat(8, axis=1)
    blocky = np.dstack([blocks] * 3)
    assert analyze.estimate_blockiness(blocky) > 1.5
    shifted = blocky[:, 3:]  # cropped, so block edges are no longer at multiples of 8
    assert analyze.estimate_blockiness(shifted) > 1.5
    smooth = np.dstack([np.tile(np.linspace(0, 255, 128, dtype=np.uint8), (128, 1))] * 3)
    assert analyze.estimate_blockiness(smooth) < 1.2


def test_recommend_illustration_and_noisy_photo():
    flat = np.zeros((200, 300, 3), np.uint8)
    flat[:, :150] = (230, 60, 60)
    flat[:, 150:] = (40, 40, 200)
    flat[80:120, 100:200] = (250, 250, 250)
    prof = analyze.recommend(flat)
    assert prof.sr_model == "esrgan_anime" and prof.denoise == 0

    rng = np.random.default_rng(5)
    base = np.dstack([np.tile(np.linspace(30, 220, 300, dtype=np.float32), (200, 1))] * 3)
    base[..., 0] *= 0.8
    noisy = np.clip(base + rng.normal(0, 14, base.shape), 0, 255).astype(np.uint8)
    prof = analyze.recommend(noisy)
    assert prof.sr_model == "esrgan" and prof.denoise >= 4 and "Auto-tune" in prof.summary


def test_new_settings_and_labels_exist():
    s = Settings()
    assert s.target == "scale" and s.ai_strength == 1.0 and s.grain == 0.0 and s.auto_tune is False
    assert set(config.TARGETS.values()) >= {"scale", "hd", "qhd", "4k", "8k", "custom"}


# ---------------------------------------------------------------- tiled blending (needs torch)
def test_feathered_tiles_have_no_seams():
    torch = pytest.importorskip("torch")
    import torch.nn as nn
    import torch.nn.functional as F
    from core.upscaler import ai_upscale

    class Nearest4(nn.Module):
        """A 'model' with no receptive field, so any tile seam would show up as an error."""

        def __init__(self):
            super().__init__()
            self.dummy = nn.Parameter(torch.zeros(1))

        def forward(self, x):
            return F.interpolate(x, scale_factor=4, mode="nearest")

    rng = np.random.default_rng(4)
    img = rng.integers(0, 256, (100, 150, 3), dtype=np.uint8)  # sizes that don't divide the tile
    want = np.repeat(np.repeat(img, 4, axis=0), 4, axis=1)

    for tile in (0, 64, 96, 128):
        got = ai_upscale(img, Nearest4().eval(), tile=tile, half="off")
        assert got.shape == want.shape
        assert np.abs(got.astype(int) - want.astype(int)).max() <= 1, f"tile={tile}"


def test_resize_to_exact_size():
    pytest.importorskip("torch")
    from core.upscaler import resize_to

    img = np.zeros((10, 20, 3), np.uint8)
    assert resize_to(img, (50, 25)).shape == (25, 50, 3)
    assert resize_to(img, (10, 5)).shape == (5, 10, 3)
    assert resize_to(img, (20, 10)) is img
