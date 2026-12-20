import io
import os
import sys
import zipfile

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import batch  # noqa: E402


def test_list_images_filters_and_sorts(tmp_path):
    for n in ("b.png", "a.JPG", "notes.txt", "c.webp"):
        (tmp_path / n).write_bytes(b"x")
    names = [p.name for p in batch.list_images(tmp_path)]
    assert names == ["a.JPG", "b.png", "c.webp"]
    assert batch.list_images(tmp_path / "missing") == []


def test_unique_path_never_overwrites(tmp_path):
    first = batch.unique_path(tmp_path, "img", ".png")
    first.write_bytes(b"1")
    second = batch.unique_path(tmp_path, "img", ".png")
    assert second != first and second.name == "img_2.png"


def test_save_image_jpg_with_alpha_falls_back_to_png(tmp_path):
    rgba = Image.fromarray(np.zeros((8, 8, 4), np.uint8), "RGBA")
    p = batch.save_image(rgba, tmp_path, "x", "JPG")
    assert p.suffix == ".png"
    rgb = Image.fromarray(np.zeros((8, 8, 3), np.uint8))
    assert batch.save_image(rgb, tmp_path, "y", "JPG").suffix == ".jpg"


def test_run_batch_without_ai_and_error_isolation(tmp_path):
    from core.pipeline import Settings

    good = tmp_path / "good.png"
    Image.fromarray(np.full((16, 16, 3), 90, np.uint8)).save(good)
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image")

    out = tmp_path / "out"
    items = batch.run_batch([("good.png", good), ("bad.png", bad)], Settings(use_ai=False, sharpen=0), out)
    assert items[0].ok and items[0].out_path.exists()
    assert not items[1].ok and items[1].error

    z = zipfile.ZipFile(io.BytesIO(batch.make_zip(items)))
    assert z.namelist() == [items[0].out_path.name]
