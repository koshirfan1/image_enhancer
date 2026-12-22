import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import history as hist  # noqa: E402
from core.pipeline import Settings  # noqa: E402


def _img(w=64, h=48, value=100, mode="RGB"):
    channels = 4 if mode == "RGBA" else 3
    return Image.fromarray(np.full((h, w, channels), value, np.uint8), mode)


def test_add_and_list_newest_first(tmp_path):
    h = hist.History(tmp_path)
    first = h.add(_img(value=10), "a.png", Settings(scale=2), seconds=1.5)
    second = h.add(_img(value=20), "b.png", Settings(scale=4), notes=["Colorize hua"])
    entries = h.entries()
    assert [e.id for e in entries] == [second.id, first.id]
    assert entries[0].notes == ["Colorize hua"] and entries[1].settings["scale"] == 2
    assert entries[1].seconds == 1.5 and (entries[0].width, entries[0].height) == (64, 48)


def test_image_roundtrip_thumb_and_bytes(tmp_path):
    h = hist.History(tmp_path)
    e = h.add(_img(200, 100, 77), "x.png", Settings())
    assert np.array(h.load_image(e.id)).mean() == 77
    thumb = Image.open(h.thumb_path(e.id))
    assert max(thumb.size) <= hist.THUMB_SIZE
    assert h.image_bytes(e.id).startswith(b"\x89PNG")


def test_rgba_result_gets_rgb_thumb(tmp_path):
    h = hist.History(tmp_path)
    e = h.add(_img(mode="RGBA", value=0), "cut.png", Settings(remove_bg=True))
    assert h.load_image(e.id).mode == "RGBA"
    assert Image.open(h.thumb_path(e.id)).mode == "RGB"


def test_trim_keeps_only_newest(tmp_path):
    h = hist.History(tmp_path, max_items=2)
    ids = [h.add(_img(value=i), f"{i}.png", Settings()).id for i in range(4)]
    kept = [e.id for e in h.entries()]
    assert kept == [ids[3], ids[2]]
    assert not list(tmp_path.glob(f"{ids[0]}*"))  # png, thumb and json all removed


def test_delete_and_clear(tmp_path):
    h = hist.History(tmp_path)
    a = h.add(_img(), "a", Settings())
    b = h.add(_img(), "b", Settings())
    h.delete(a.id)
    assert [e.id for e in h.entries()] == [b.id]
    h.clear()
    assert h.entries() == [] and not list(tmp_path.iterdir())


def test_corrupt_entry_is_skipped(tmp_path):
    h = hist.History(tmp_path)
    ok = h.add(_img(), "ok", Settings())
    (tmp_path / "19990101_000000_000000.json").write_text("{not json", encoding="utf-8")
    assert [e.id for e in h.entries()] == [ok.id]


def test_diff_lists_only_changes(tmp_path):
    h = hist.History(tmp_path)
    a = h.add(_img(64, 48), "a", Settings(sr_model="esrgan", scale=4, faces=False), seconds=10)
    b = h.add(_img(32, 24), "b", Settings(sr_model="general_v3", scale=2, faces=False), seconds=3)
    rows = {label: (va, vb) for label, va, vb in hist.diff(a, b)}
    assert rows["Upscale model"] == ("Photo (best quality)", "General (fast, light)")
    assert rows["Scale"] == ("4", "2")
    assert rows["Time (sec)"] == ("10", "3")
    assert rows["Output pixels"] == ("64 x 48", "32 x 24")
    assert "Face restore" not in rows  # unchanged


def test_label_summarises_operations(tmp_path):
    h = hist.History(tmp_path)
    e = h.add(_img(), "old.jpg", Settings(scale=4, colorize=True, faces=True))
    assert "old.jpg" in e.label and "4x" in e.label and "color" in e.label and "faces" in e.label
