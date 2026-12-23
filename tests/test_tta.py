import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.tta import self_ensemble  # noqa: E402


def _nearest2(img, progress_cb=None):
    if progress_cb:
        progress_cb(1.0)
    return img.repeat(2, axis=0).repeat(2, axis=1)


@pytest.mark.parametrize("n,calls", [(1, 1), (4, 4), (8, 8)])
def test_ensemble_restores_orientation(n, calls):
    img = np.random.default_rng(0).integers(0, 256, (13, 29, 3), dtype=np.uint8)
    seen, progress = [], []

    def fn(x, cb):
        seen.append(x.shape)
        return _nearest2(x, cb)

    out = self_ensemble(fn, img, n, progress.append)
    assert len(seen) == calls
    assert np.array_equal(out, _nearest2(img))  # every flip/transpose was undone correctly
    assert progress == sorted(progress) and progress[-1] == pytest.approx(1.0)


def test_ensemble_averages_differences():
    values = iter([10, 20, 30, 40])
    out = self_ensemble(lambda x, cb: np.full_like(x, next(values)), np.zeros((4, 4, 3), np.uint8), 4)
    assert out.dtype == np.uint8 and (out == 25).all()
