import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
from core import analyze  # noqa: E402


def test_every_model_label_has_an_asset():
    for label, key in config.UPSCALE_MODELS.items():
        assert key in config.ASSETS, label
        assert config.ASSETS[key]["url"].startswith("https://")


def test_architectures_output_4x():
    torch = pytest.importorskip("torch")
    from core.model import RRDBNet, SRVGGNetCompact

    x = torch.zeros(1, 3, 16, 24)
    with torch.no_grad():
        assert RRDBNet(num_block=1)(x).shape == (1, 3, 64, 96)
        assert SRVGGNetCompact(num_conv=2)(x).shape == (1, 3, 64, 96)


def test_real_layer_names_match_official_weights():
    pytest.importorskip("torch")
    from core.model import RRDBNet, SRVGGNetCompact

    rr = RRDBNet(num_block=23).state_dict()
    assert "body.22.rdb3.conv5.weight" in rr and "conv_hr.weight" in rr
    vgg = SRVGGNetCompact(num_conv=32).state_dict()
    assert "body.0.weight" in vgg and "body.1.weight" in vgg  # PReLU params
    assert "body.66.weight" in vgg  # last conv: 2 + 32*2 = 66


def test_illustration_hint():
    flat = np.zeros((200, 300, 3), np.uint8)
    flat[:, :150] = (230, 60, 60)
    flat[:, 150:] = (40, 40, 200)
    flat[80:120, 100:200] = (250, 250, 250)
    assert analyze.looks_like_illustration(flat)

    rng = np.random.default_rng(0)
    noisy = rng.integers(0, 256, (200, 300, 3), dtype=np.uint8)
    assert not analyze.looks_like_illustration(noisy)
