"""High-level pipeline: settings -> enhanced image. UI-independent."""
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageOps

import config
from core import analyze, filters, registry, restore, target, tta, zoo


@dataclass
class Settings:
    # AI upscale / speed
    use_ai: bool = True
    sr_model: str = "esrgan"  # esrgan | esrgan_anime | general_v3 | zoo:<id> | local:<file>
    scale: int = 4
    # AI HD Scaler
    target: str = "scale"          # scale | hd | qhd | 4k | 8k | custom
    custom_long_side: int = 2560   # px, used when target == custom
    auto_tune: bool = False        # pick model + denoise + JPEG fix from the image itself
    ai_strength: float = 1.0       # 1 = pure AI, lower = mix in a plain upscale (less "painted")
    grain: float = 0.0             # subtle film grain at the end, 0..1
    tile: int = -1            # -1 auto, 0 whole image, else tile size
    tta: int = 1              # self-ensemble: 1 off, 4 or 8 passes averaged
    half: str = "auto"        # auto | on | off
    # old photo restore
    scratches: bool = False
    scratch_sens: float = 0.5
    jpeg_fix: int = 0
    auto_levels: float = 0.0
    # colorize
    colorize: bool = False
    color_model: str = "ddcolor_int8"
    color_strength: float = 1.0
    # faces
    faces: bool = False
    face_model: str = "gfpgan"   # gfpgan | codeformer
    face_fidelity: float = 0.7   # CodeFormer only: higher = closer to the original face
    face_strength: float = 0.8
    # filters
    denoise: int = 0
    sharpen: float = 0.3
    clahe: float = 0.0
    saturation: float = 1.0
    # background
    remove_bg: bool = False
    bg_model: str = "u2net"
    bg_mode: str = "Transparent"
    bg_color: str = "#ffffff"
    bg_feather: float = 1.0


@dataclass
class Result:
    image: np.ndarray                      # RGB uint8
    alpha: Optional[np.ndarray] = None     # uint8 HxW or None
    notes: list = field(default_factory=list)


def load_image(file_or_path):
    """Returns (rgb ndarray, alpha ndarray or None)."""
    src = ImageOps.exif_transpose(Image.open(file_or_path))
    alpha = None
    if src.mode in ("RGBA", "LA") or "transparency" in src.info:
        alpha = np.array(src.convert("RGBA").getchannel("A"))
    return np.array(src.convert("RGB")), alpha


def plan_for(h: int, w: int, settings: Settings):
    """Output plan without loading the model (its scale comes from metadata / file name)."""
    return target.plan(h, w, settings, zoo.guess_scale(settings.sr_model))


def output_too_big(shape, settings: Settings) -> bool:
    h, w = shape[:2]
    size = plan_for(h, w, settings).out_size or (w, h)
    return max(size) > config.MAX_OUTPUT_SIDE


def _ai_stage(out, s: Settings, report):
    """One model pass per planned size: model -> exact size -> optional blend with a plain upscale.

    Returns (image, plan). The plan is rebuilt with the loaded model's real scale.
    """
    report(0.08, "Model load ho raha hai (pehli baar download hoga)...")
    model = registry.get_esrgan(s.sr_model, lambda p: report(0.08, f"Model download... {int(p * 100)}%"))
    from core.upscaler import ai_upscale, resize_to

    h, w = out.shape[:2]
    plan = target.plan(h, w, s, int(getattr(model, "scale", config.MODEL_SCALE)))
    n = plan.passes
    for i, size in enumerate(plan.sizes):
        src = out
        up = tta.self_ensemble(
            lambda x, cb: ai_upscale(x, model, tile=s.tile, half=s.half, progress_cb=cb),
            src, s.tta,
            progress_cb=lambda p, i=i: report(0.10 + 0.55 * ((i + p) / n), f"AI upscale {i + 1}/{n}... {int(p * 100)}%"),
        )
        up = resize_to(up, size)
        if s.ai_strength < 0.999:
            up = filters.blend(up, resize_to(src, size), s.ai_strength)
        out = up
    return out, plan


def enhance(img_rgb, settings: Settings, src_alpha=None, progress_cb=None) -> Result:
    """progress_cb(fraction 0..1, text)."""
    report = progress_cb or (lambda p, t: None)
    s = settings
    notes = []
    h, w = img_rgb.shape[:2]
    out = img_rgb

    # 0. auto-tune: look at the image, pick model and pre-cleaning
    if s.auto_tune:
        report(0.01, "Image analyze ho rahi hai...")
        prof = analyze.recommend(img_rgb)
        s = replace(s, sr_model=prof.sr_model, denoise=max(s.denoise, prof.denoise),
                    jpeg_fix=max(s.jpeg_fix, prof.jpeg_fix))
        notes.append(prof.summary)
    plan = plan_for(h, w, s)

    # 1. old photo restoration
    if s.scratches or s.jpeg_fix or s.auto_levels:
        report(0.02, "Old photo restore...")
        if s.scratches:
            out = restore.remove_scratches(out, s.scratch_sens)
        if s.jpeg_fix:
            out = restore.reduce_jpeg_artifacts(out, s.jpeg_fix)
        if s.auto_levels:
            out = restore.auto_levels(out, s.auto_levels)

    # 2. denoise
    if s.denoise:
        report(0.06, "Denoise...")
        out = filters.denoise(out, s.denoise)

    # 2b. colorize (before upscale: cheaper, and later steps see the coloured image)
    if s.colorize:
        report(0.07, "Colorize (pehli baar model download hoga)...")
        colorizer = registry.get_colorizer(s.color_model, lambda p: report(0.07, f"Colorize model download... {int(p * 100)}%"))
        out = colorizer.colorize(out, s.color_strength)
        notes.append("Colorize hua")
    base = out  # smaller image, reused for background mask

    # 3. AI upscale
    if s.use_ai and plan.passes:
        out, plan = _ai_stage(out, s, report)
        ow, oh = plan.out_size
        notes.append(f"AI upscale: {w} x {h} -> {ow} x {oh} ({plan.passes} pass)")
    if plan.note:
        notes.append(plan.note)

    # 4. faces (after upscale so faces get the full resolution)
    if s.faces:
        report(0.68, "Face restore (pehli baar ~340-380 MB model download hoga)...")
        restorer = registry.get_faces(s.face_model, lambda p: report(0.68, f"Face model download... {int(p * 100)}%"))
        out, n = restorer.restore(out, s.face_strength, s.face_fidelity)
        notes.append(f"{n} chehra restore hua" if n else "Koi chehra nahi mila")

    # 5. look
    report(0.85, "Filters...")
    out = filters.local_contrast(out, s.clahe)
    out = filters.sharpen(out, s.sharpen)
    out = filters.saturation(out, s.saturation)
    out = filters.add_grain(out, s.grain)

    # 6. background
    alpha = None
    if src_alpha is not None:
        alpha = cv2.resize(src_alpha, (out.shape[1], out.shape[0]), interpolation=cv2.INTER_LINEAR)
    if s.remove_bg:
        report(0.92, "Background remove (pehli baar model download hoga)...")
        from core.background import composite
        remover = registry.get_background(s.bg_model, lambda p: report(0.92, f"BG model download... {int(p * 100)}%"))
        mask = remover.mask(base, s.bg_feather)
        out, bg_alpha = composite(out, mask, s.bg_mode, s.bg_color)
        if bg_alpha is not None:
            alpha = bg_alpha if alpha is None else (alpha.astype(np.float32) * bg_alpha / 255).astype(np.uint8)
        notes.append(f"Background hataya ({s.bg_mode})")

    report(1.0, "Ho gaya")
    return Result(out, alpha, notes)


def to_pil(result: Result):
    img = Image.fromarray(result.image)
    if result.alpha is not None:
        img = img.convert("RGBA")
        img.putalpha(Image.fromarray(result.alpha))
    return img


def save_result(pil_image, stem="enhanced"):
    name = f"{stem}_{datetime.now():%Y%m%d_%H%M%S}.png"
    path = config.OUTPUT_DIR / name
    pil_image.save(path, format="PNG")
    return path
