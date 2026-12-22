import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
from core import target, zoo  # noqa: E402
from core.pipeline import Settings, plan_for  # noqa: E402


def test_curated_entries_are_well_formed():
    assert len(zoo.CURATED) >= 5
    names = [e.filename for e in zoo.CURATED.values()]
    assert len(set(names)) == len(names)
    for key, e in zoo.CURATED.items():
        assert key == e.id and e.url.startswith("https://") and e.url.endswith(e.filename)
        assert e.scale in (1, 2, 3, 4) and e.min_bytes > 0 and e.license
        assert e.filename.endswith((".pth", ".safetensors"))


def test_choices_builtin_curated_and_local(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ZOO_DIR", tmp_path)
    for n in ("2x_Foo.pth", "bar.safetensors", "notes.txt", "BSRGAN.pth"):
        (tmp_path / n).write_bytes(b"x")
    c = zoo.choices()
    assert list(c)[: len(config.UPSCALE_MODELS)] == list(config.UPSCALE_MODELS)
    assert c["4x-UltraSharp [zoo]"] == "zoo:ultrasharp"
    assert c["Local: 2x_Foo.pth"] == "local:2x_Foo.pth"
    assert zoo.local_files() == ["2x_Foo.pth", "bar.safetensors"]  # curated file and txt excluded
    assert len(set(c.values())) == len(c)
    assert zoo.label_for("local:bar.safetensors") == "Local: bar.safetensors"


@pytest.mark.parametrize("name,scale", [
    ("2x_Foo.pth", 2), ("x4_model.pth", 4), ("4xUltra.safetensors", 4), ("RealESRGAN_x2plus.pth", 2),
    ("1x_JPEG.pth", 1), ("BSRGANx2.pth", 2), ("8x_big.pth", 8), ("plain.pth", 4),
])
def test_guess_scale_from_file_name(name, scale):
    assert zoo.guess_scale(f"local:{name}") == scale


def test_guess_scale_builtin_and_curated():
    assert zoo.guess_scale("esrgan") == 4 and zoo.guess_scale("general_v3") == 4
    assert zoo.guess_scale("zoo:x2plus") == 2 and zoo.guess_scale("zoo:ultrasharp") == 4


def test_plan_with_2x_model_uses_more_passes():
    s = Settings(target="scale", scale=4)
    p = target.plan(100, 200, s, model_scale=2)
    assert p.passes == 2 and p.sizes == [(400, 200), (800, 400)]
    assert plan_for(100, 200, Settings(sr_model="zoo:x2plus", scale=2)).passes == 1


def test_plan_hd_target_with_2x_and_1x_models():
    p = target.plan(270, 480, Settings(target="4k"), model_scale=2)  # 8x -> three 2x passes
    assert p.passes == 3 and p.out_size == (3840, 2160)
    p = target.plan(100, 100, Settings(target="8k"), model_scale=2)
    assert p.out_size == (800, 800) and p.note  # capped at 8x for 2x models
    p = target.plan(540, 960, Settings(target="4k"), model_scale=1)
    assert p.passes == 1 and p.out_size == (3840, 2160)


def test_missing_local_file_is_reported():
    with pytest.raises(FileNotFoundError):
        zoo.ensure_file("local:does_not_exist_123.pth")


# ---------------------------------------------------------------- upscaler rules (needs torch)
def _fake_model(scale, **rules):
    torch = pytest.importorskip("torch")
    import torch.nn as nn
    import torch.nn.functional as F

    class Fake(nn.Module):
        def __init__(self):
            super().__init__()
            self.dummy = nn.Parameter(torch.zeros(1))
            self.scale = scale
            for k, v in rules.items():
                setattr(self, k, v)

        def forward(self, x):
            m = getattr(self, "multiple_of", 1)
            assert x.shape[2] % m == 0 and x.shape[3] % m == 0, "padding rule ignored"
            assert min(x.shape[2:]) >= getattr(self, "min_size", 0)
            return F.interpolate(x, scale_factor=self.scale, mode="nearest")

    return Fake().eval()


@pytest.mark.parametrize("scale", [1, 2])
@pytest.mark.parametrize("tile", [0, 64])
def test_scale_and_multiple_of_padding(scale, tile):
    model = _fake_model(scale, multiple_of=8, min_size=48)
    from core.upscaler import ai_upscale

    img = np.random.default_rng(0).integers(0, 256, (37, 101, 3), dtype=np.uint8)
    want = np.repeat(np.repeat(img, scale, axis=0), scale, axis=1)
    got = ai_upscale(img, model, tile=tile, half="off")
    assert got.shape == want.shape
    assert np.abs(got.astype(int) - want.astype(int)).max() <= 1
