"""Output-size planning for the AI HD Scaler. Pure maths, no torch.

A plan is a list of intermediate sizes. Every pass runs the 4x model and is then resized to that
pass's size, so a target above 4x is reached with two gentler passes (e.g. 8x = 2.83x then 2.83x).
"""
import math
from dataclasses import dataclass, field

import config


@dataclass
class Plan:
    sizes: list = field(default_factory=list)   # [(w, h), ...] size after each pass
    factor: float = 1.0
    note: str = ""

    @property
    def passes(self) -> int:
        return len(self.sizes)

    @property
    def out_size(self):
        return self.sizes[-1] if self.sizes else None


def _n_passes(factor: float, model_scale: int) -> int:
    if model_scale <= 1:
        return 1  # restore-only model: one pass, then a plain resize to the target
    return max(1, math.ceil(math.log(factor) / math.log(model_scale) - 1e-9))


def _max_factor(model_scale: int) -> float:
    if model_scale < 2:
        return config.MAX_AI_FACTOR
    return float(model_scale) ** (2 if model_scale >= 4 else 3)  # 4x: two passes, 2x: three passes


def plan(h: int, w: int, settings, model_scale: int = 4) -> Plan:
    """Work out the AI passes for an h x w image. `settings` needs use_ai, target, scale, custom_long_side."""
    if not settings.use_ai:
        return Plan([], 1.0)

    note = ""
    if settings.target == "scale":
        factor = float(settings.scale)
    else:
        long_side = (settings.custom_long_side if settings.target == "custom"
                     else config.TARGET_LONG_SIDE.get(settings.target, 3840))
        factor = long_side / max(h, w)
        if factor <= 1.02:
            return Plan([], 1.0, f"Image ({w} x {h}) pehle se target ({long_side} px) ke barabar ya bari hai, AI upscale skip.")
        limit = _max_factor(model_scale)
        if factor > limit:
            factor = limit
            note = f"Image bohot chhoti hai, sirf {limit:g}x tak upscale kiya (target tak nahi pahunch saka)."

    n = _n_passes(factor, model_scale)
    sizes = []
    for i in range(1, n + 1):
        f = factor ** (i / n)
        sizes.append((round(w * f), round(h * f)))
    sizes[-1] = (round(w * factor), round(h * factor))  # exact final size, no rounding drift
    return Plan(sizes, factor, note)
