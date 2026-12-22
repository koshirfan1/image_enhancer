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


def plan(h: int, w: int, settings) -> Plan:
    """Work out the AI passes for an h x w image. `settings` needs use_ai, target, scale, custom_long_side."""
    if not settings.use_ai:
        return Plan([], 1.0)

    if settings.target == "scale":
        factor = float(settings.scale)
        return Plan([(round(w * factor), round(h * factor))], factor)

    long_side = (settings.custom_long_side if settings.target == "custom"
                 else config.TARGET_LONG_SIDE.get(settings.target, 3840))
    factor = long_side / max(h, w)

    if factor <= 1.02:
        return Plan([], 1.0, f"Image ({w} x {h}) pehle se target ({long_side} px) ke barabar ya bari hai, AI upscale skip.")

    note = ""
    if factor > config.MAX_AI_FACTOR:
        factor = config.MAX_AI_FACTOR
        note = f"Image bohot chhoti hai, sirf {config.MAX_AI_FACTOR:g}x tak upscale kiya (target tak nahi pahunch saka)."

    n = max(1, math.ceil(math.log(factor) / math.log(config.MODEL_SCALE) - 1e-9))
    sizes = []
    for i in range(1, n + 1):
        f = factor ** (i / n)
        sizes.append((round(w * f), round(h * f)))
    sizes[-1] = (round(w * factor), round(h * factor))  # exact final size, no rounding drift
    return Plan(sizes, factor, note)
