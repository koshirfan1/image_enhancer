import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
from core import analyze  # noqa: E402
from core.colorize import Colorizer  # noqa: E402


class _FakeSession:
    """Pretends to be the ONNX model: predicts a fixed colour (a, b)."""

    def __init__(self, a=0.0, b=0.0):
        self.a, self.b = a, b
        self.last_input = None

    def run(self, _outputs, feed):
        self.last_input = next(iter(feed.values()))
        out = np.zeros((1, 2, 512, 512), np.float32)
        out[:, 0], out[:, 1] = self.a, self.b
        return [out]


def _colorizer(session):
    c = object.__new__(Colorizer)
    c.session, c.input_name = session, "input"
    return c


def _gradient(h=40, w=60):
    g = np.linspace(30, 220, w, dtype=np.uint8)
    return np.tile(g, (h, 1))[..., None].repeat(3, axis=2)


def test_assets_registered():
    for key in config.COLOR_MODELS.values():
        assert key in config.ASSETS and config.ASSETS[key]["url"].startswith("https://")


def test_model_input_is_512_grey_rgb():
    fake = _FakeSession()
    _colorizer(fake).colorize(_gradient())
    x = fake.last_input
    assert x.shape == (1, 3, 512, 512) and x.dtype == np.float32
    assert 0.0 <= x.min() and x.max() <= 1.0
    assert np.allclose(x[0, 0], x[0, 1], atol=1e-3) and np.allclose(x[0, 1], x[0, 2], atol=1e-3)  # grey


def test_zero_colour_keeps_image_grey_and_same_size():
    out = _colorizer(_FakeSession()).colorize(_gradient(40, 60))
    assert out.shape == (40, 60, 3) and out.dtype == np.uint8
    assert np.abs(out[..., 0].astype(int) - out[..., 2].astype(int)).max() <= 2


def test_predicted_colour_changes_hue_and_strength_scales_it():
    img = _gradient()
    warm = _colorizer(_FakeSession(a=30, b=40)).colorize(img, 1.0)  # reddish/yellow
    assert warm[..., 0].mean() > warm[..., 2].mean()  # red > blue
    weak = _colorizer(_FakeSession(a=30, b=40)).colorize(img, 0.3)
    spread = lambda a: float(np.abs(a[..., 0].astype(int) - a[..., 2].astype(int)).mean())  # noqa: E731
    assert spread(weak) < spread(warm)


def test_is_grayscale():
    assert analyze.is_grayscale(_gradient())
    rng = np.random.default_rng(1)
    colour = rng.integers(0, 256, (120, 160, 3), dtype=np.uint8)
    assert not analyze.is_grayscale(colour)


def test_grey_photo_is_not_flagged_as_illustration():
    assert not analyze.looks_like_illustration(_gradient(200, 300))
