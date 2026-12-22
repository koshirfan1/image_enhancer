"""Load zoo/local upscalers with spandrel and give them the same interface as the built-in models.

Needs: torch + spandrel (pip install -r requirements-zoo.txt).
"""
import torch.nn as nn

from core import zoo


class ZooModel(nn.Module):
    """Wraps a spandrel descriptor so the tiled upscaler can treat it like any other model."""

    def __init__(self, descriptor, mem_factor=0.5):
        super().__init__()
        self.net = descriptor.model
        self.scale = int(descriptor.scale)
        req = descriptor.size_requirements
        self.multiple_of = max(1, int(req.multiple_of))
        self.min_size = int(req.minimum)
        self.square = bool(req.square)
        self.supports_half = bool(descriptor.supports_half)
        self.mem_factor = mem_factor

    def forward(self, x):
        return self.net(x)


def _import_spandrel():
    try:
        import spandrel
    except ImportError as e:
        raise RuntimeError("spandrel install nahi hai. requirements-zoo.txt ke steps follow karein "
                           "(pehle CUDA torchvision, phir spandrel)") from e
    try:  # optional package with more architectures
        import spandrel_extra_arches
        spandrel_extra_arches.install()
    except Exception:  # noqa: BLE001 - optional
        pass
    return spandrel


def load(key, device, progress_cb=None) -> ZooModel:
    spandrel = _import_spandrel()  # fail early, before a long download
    path = zoo.ensure_file(key, progress_cb)
    descriptor = spandrel.ModelLoader().load_from_file(str(path))
    if not isinstance(descriptor, spandrel.ImageModelDescriptor):
        raise ValueError("Ye image upscaler model nahi hai")
    if descriptor.input_channels != 3 or descriptor.output_channels != 3:
        raise ValueError("Sirf RGB (3-channel) models supported hain")
    return ZooModel(descriptor, zoo.mem_factor(key)).eval().to(device)
