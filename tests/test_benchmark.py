import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import benchmark as bm  # noqa: E402


def _img(h=600, w=800):
    return np.random.default_rng(0).integers(0, 256, (h, w, 3), dtype=np.uint8)


def _nearest4(key, low):
    return low.repeat(4, axis=0).repeat(4, axis=1)


def test_metrics_identical_and_different():
    a = _img(64, 64)
    assert bm.psnr(a, a) == float("inf") and bm.ssim(a, a) == pytest.approx(1.0)
    b = 255 - a
    assert bm.psnr(a, b) < 15 and bm.ssim(a, b) < 0.5


def test_prepare_reference_and_visual():
    low, truth = bm.prepare(_img(), crop=128, reference=True)
    assert low.shape == (128, 128, 3) and truth.shape == (512, 512, 3)
    low, truth = bm.prepare(_img(), crop=192)
    assert low.shape == (192, 192, 3) and truth is None
    with pytest.raises(ValueError):
        bm.prepare(_img(60, 60), crop=128, reference=True)


def test_run_isolates_failures_and_scores():
    def fn(key, low):
        if key == "bad":
            raise RuntimeError("boom")
        out = _nearest4(key, low)
        return out[::2, ::2] if key == "x2" else out  # a 2x model gets resized to 4x

    res = bm.run(_img(), {"A": "a", "B": "bad", "C": "x2"}, crop=128, reference=True, upscale_fn=fn)
    by = {r.name: r for r in res}
    assert by["B"].error == "boom" and by["B"].image is None
    assert by["A"].image.shape == by["C"].image.shape == (512, 512, 3)
    assert by["A"].psnr is not None and by[bm.BASELINE].ssim is not None


def test_contact_sheet_layout():
    res = bm.run(_img(), {"A": "a", "B": "b"}, crop=128, upscale_fn=_nearest4)
    sheet = bm.contact_sheet(res, cols=3)  # baseline + 2 models
    assert sheet.width == 3 * 512 + 2 * 6 and sheet.height == 512 + 28
    with pytest.raises(ValueError):
        bm.contact_sheet([bm.Result("x", error="nope")])
