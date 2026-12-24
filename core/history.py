"""Result history on disk: PNG + thumbnail + settings per run. UI-independent, no torch needed."""
import dataclasses
import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from PIL import Image

import config
from core import zoo

THUMB_SIZE = 320

KEY_LABELS = {
    "use_ai": "AI upscale", "sr_model": "Upscale model", "scale": "Scale", "tile": "Tile", "half": "FP16",
    "target": "Output size", "custom_long_side": "Custom long side", "auto_tune": "Auto-tune",
    "ai_strength": "AI strength", "grain": "Natural grain",
    "scratches": "Scratch removal", "scratch_sens": "Scratch sensitivity", "jpeg_fix": "JPEG fix",
    "auto_levels": "Auto levels", "colorize": "Colorize", "color_model": "Colorize model",
    "color_strength": "Color strength", "faces": "Face restore", "face_strength": "Face strength",
    "denoise": "Denoise", "sharpen": "Sharpen", "clahe": "Local contrast", "saturation": "Saturation",
    "remove_bg": "Background remove", "bg_model": "BG model", "bg_mode": "Background",
    "tta": "Self-ensemble", "face_model": "Face model", "face_fidelity": "CodeFormer fidelity",
    "bg_color": "BG color", "bg_feather": "Edge softness",
}


def fmt_value(key, value):
    if isinstance(value, bool):
        return "On" if value else "Off"
    if key == "sr_model":
        return zoo.label_for(value)
    if key == "face_model":
        return _reverse(config.FACE_MODELS, value)
    if key == "color_model":
        return _reverse(config.COLOR_MODELS, value)
    if key == "bg_model":
        return _reverse(config.BG_MODELS, value)
    if key == "target":
        return _reverse(config.TARGETS, value)
    if key == "tile":
        return {-1: "Auto", 0: "Whole image"}.get(value, str(value))
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def _reverse(mapping, value):
    for label, v in mapping.items():
        if v == value:
            return label
    return str(value)


@dataclass
class Entry:
    id: str
    name: str
    created: str
    settings: dict
    notes: list = field(default_factory=list)
    width: int = 0
    height: int = 0
    seconds: float = 0.0

    @property
    def label(self) -> str:
        when = self.created.replace("T", " ")[5:16]  # "12-20 14:03"
        s = self.settings
        ops = []
        if s.get("use_ai"):
            ops.append(f"{s.get('scale', 4)}x")
        for key, text in (("colorize", "color"), ("faces", "faces"), ("remove_bg", "bg"), ("scratches", "scratch")):
            if s.get(key):
                ops.append(text)
        tail = " ".join(ops) or "filters"
        return f"{when} | {self.name} | {self.width}x{self.height} | {tail}"


class History:
    def __init__(self, directory=None, max_items=None):
        self.dir = Path(directory) if directory else config.HISTORY_DIR
        self.max_items = max_items or config.MAX_HISTORY
        self.dir.mkdir(parents=True, exist_ok=True)

    # ---- paths -------------------------------------------------------
    def _path(self, entry_id, suffix):
        return self.dir / f"{entry_id}{suffix}"

    def thumb_path(self, entry_id) -> Path:
        return self._path(entry_id, "_thumb.jpg")

    # ---- write -------------------------------------------------------
    def add(self, image: Image.Image, name, settings, notes=(), seconds=0.0) -> Entry:
        entry_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        settings = dataclasses.asdict(settings) if dataclasses.is_dataclass(settings) else dict(settings)
        entry = Entry(entry_id, str(name), datetime.now().isoformat(timespec="seconds"), settings,
                      list(notes), image.width, image.height, round(float(seconds), 2))

        image.save(self._path(entry_id, ".png"), format="PNG")
        self._make_thumb(image).save(self.thumb_path(entry_id), format="JPEG", quality=85)
        self._path(entry_id, ".json").write_text(
            json.dumps(dataclasses.asdict(entry), ensure_ascii=False), encoding="utf-8")
        self._trim()
        return entry

    @staticmethod
    def _make_thumb(image: Image.Image) -> Image.Image:
        t = image.copy()
        t.thumbnail((THUMB_SIZE, THUMB_SIZE))
        if t.mode == "RGBA":
            bg = Image.new("RGB", t.size, (200, 200, 200))
            bg.paste(t, mask=t.getchannel("A"))
            return bg
        return t.convert("RGB")

    def _trim(self):
        for entry in self.entries()[self.max_items:]:
            self.delete(entry.id)

    # ---- read --------------------------------------------------------
    def entries(self):
        """Newest first. Unreadable entries are skipped."""
        out = []
        for f in sorted(self.dir.glob("*.json"), reverse=True):
            try:
                out.append(Entry(**json.loads(f.read_text(encoding="utf-8"))))
            except (OSError, ValueError, TypeError):
                continue
        return out

    def get(self, entry_id):
        return next((e for e in self.entries() if e.id == entry_id), None)

    def load_image(self, entry_id) -> Image.Image:
        with Image.open(self._path(entry_id, ".png")) as im:
            return im.copy()

    def image_bytes(self, entry_id) -> bytes:
        return self._path(entry_id, ".png").read_bytes()

    # ---- delete ------------------------------------------------------
    def delete(self, entry_id):
        for suffix in (".png", "_thumb.jpg", ".json"):
            self._path(entry_id, suffix).unlink(missing_ok=True)

    def clear(self):
        for e in self.entries():
            self.delete(e.id)


def default() -> History:
    return History()


def diff(a: Entry, b: Entry):
    """Rows (label, value_a, value_b) for everything that differs between two runs."""
    rows = []
    for key in KEY_LABELS:
        va, vb = a.settings.get(key), b.settings.get(key)
        if va != vb:
            rows.append((KEY_LABELS[key], fmt_value(key, va), fmt_value(key, vb)))
    if (a.width, a.height) != (b.width, b.height):
        rows.append(("Output pixels", f"{a.width} x {a.height}", f"{b.width} x {b.height}"))
    if a.seconds != b.seconds:
        rows.append(("Time (sec)", f"{a.seconds:g}", f"{b.seconds:g}"))
    return rows
