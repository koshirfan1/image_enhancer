import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
from core.faces import FaceRestorer  # noqa: E402


class _Input:
    def __init__(self, name, type_):
        self.name, self.type = name, type_


class _Session:
    def __init__(self, inputs):
        self.inputs, self.feed = inputs, None

    def get_inputs(self):
        return self.inputs

    def run(self, _outputs, feed):
        self.feed = feed
        return [feed["input"]]  # echo the (normalised) image back


def _restorer(inputs):
    r = object.__new__(FaceRestorer)
    r.session, r.input_name = _Session(inputs), "input"
    return r


def test_face_models_have_assets():
    for key in config.FACE_MODELS.values():
        assert config.ASSETS[key]["url"].startswith("https://")


def test_gfpgan_gets_only_the_image_and_roundtrips_pixels():
    r = _restorer([_Input("input", "tensor(float)")])
    crop = np.random.default_rng(0).integers(0, 256, (512, 512, 3), dtype=np.uint8)
    out = r._enhance_crop(crop)
    assert list(r.session.feed) == ["input"]
    assert r.session.feed["input"].shape == (1, 3, 512, 512)
    assert np.abs(out.astype(int) - crop.astype(int)).max() <= 1  # normalise -> denormalise


def test_codeformer_gets_fidelity_as_double():
    r = _restorer([_Input("input", "tensor(float)"), _Input("weight", "tensor(double)")])
    r._enhance_crop(np.zeros((512, 512, 3), np.uint8), fidelity=0.35)
    weight = r.session.feed["weight"]
    assert weight.dtype == np.float64 and weight.shape == (1,) and weight[0] == 0.35
