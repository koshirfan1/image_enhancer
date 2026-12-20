import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import filters  # noqa: E402


def _img():
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, (32, 48, 3), dtype=np.uint8)


def test_noop_values_return_same_image():
    img = _img()
    assert filters.denoise(img, 0) is img
    assert filters.sharpen(img, 0) is img
    assert filters.local_contrast(img, 0) is img
    assert filters.saturation(img, 1.0) is img


def test_filters_keep_shape_and_dtype():
    img = _img()
    for out in (
        filters.denoise(img, 5),
        filters.sharpen(img, 0.5),
        filters.local_contrast(img, 2.0),
        filters.saturation(img, 1.3),
    ):
        assert out.shape == img.shape
        assert out.dtype == np.uint8
