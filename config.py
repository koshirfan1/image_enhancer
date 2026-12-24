"""Central paths, constants and downloadable assets."""
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
MODELS_DIR = ROOT_DIR / "models"
ZOO_DIR = MODELS_DIR / "zoo"  # drop extra .pth / .safetensors upscalers here
INPUT_DIR = ROOT_DIR / "input"
OUTPUT_DIR = ROOT_DIR / "output"
HISTORY_DIR = ROOT_DIR / "history"
MAX_HISTORY = 30  # oldest results are removed beyond this

for _d in (MODELS_DIR, ZOO_DIR, INPUT_DIR, OUTPUT_DIR, HISTORY_DIR):
    _d.mkdir(exist_ok=True)

MODEL_SCALE = 4  # native scale of RealESRGAN_x4plus
SUPPORTED_TYPES = ["png", "jpg", "jpeg", "webp", "bmp"]
MAX_OUTPUT_SIDE = 8000
COMPARE_MAX_SIDE = 3200  # slider viewer downsizes huge results for the browser

_GH = "https://github.com"
ASSETS = {
    "esrgan": {
        "url": f"{_GH}/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        "path": MODELS_DIR / "RealESRGAN_x4plus.pth",
        "min_bytes": 60_000_000,
    },
    "esrgan_anime": {
        "url": f"{_GH}/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
        "path": MODELS_DIR / "RealESRGAN_x4plus_anime_6B.pth",
        "min_bytes": 15_000_000,
    },
    "general_v3": {
        "url": f"{_GH}/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth",
        "path": MODELS_DIR / "realesr-general-x4v3.pth",
        "min_bytes": 4_000_000,
    },
    "gfpgan": {
        "url": f"{_GH}/facefusion/facefusion-assets/releases/download/models-3.0.0/gfpgan_1.4.onnx",
        "mirrors": ["https://huggingface.co/facefusion/models-3.0.0/resolve/main/gfpgan_1.4.onnx"],
        "path": MODELS_DIR / "gfpgan_1.4.onnx",
        "min_bytes": 300_000_000,
    },
    "ddcolor_int8": {
        "url": "https://huggingface.co/momoapps/optimix-models/resolve/main/ddcolor-paper-tiny-int8.onnx",
        "path": MODELS_DIR / "ddcolor-paper-tiny-int8.onnx",
        "min_bytes": 50_000_000,
    },
    "ddcolor_fp32": {
        "url": "https://huggingface.co/momoapps/optimix-models/resolve/main/ddcolor-paper-tiny.onnx",
        "path": MODELS_DIR / "ddcolor-paper-tiny.onnx",
        "min_bytes": 200_000_000,
    },
    "codeformer": {
        "url": "https://huggingface.co/facefusion/models-3.0.0/resolve/main/codeformer.onnx",
        "mirrors": [f"{_GH}/facefusion/facefusion-assets/releases/download/models-3.0.0/codeformer.onnx"],
        "path": MODELS_DIR / "codeformer.onnx",
        "min_bytes": 350_000_000,
    },
    "yunet": {
        # OpenCV 5 needs the dynamic-input "2026may" YuNet (the 2023mar one has a fixed input size)
        "url": "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2026may.onnx",
        "mirrors": [
            "https://huggingface.co/pollen-robotics/face_detection_yunet_2026may/resolve/main/face_detection_yunet_2026may.onnx",
            f"{_GH}/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2026may.onnx",
        ],
        "path": MODELS_DIR / "face_detection_yunet_2026may.onnx",
        "min_bytes": 100_000,
    },
    "u2net": {
        "url": f"{_GH}/danielgatis/rembg/releases/download/v0.0.0/u2net.onnx",
        "path": MODELS_DIR / "u2net.onnx",
        "min_bytes": 150_000_000,
    },
    "u2netp": {
        "url": f"{_GH}/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx",
        "path": MODELS_DIR / "u2netp.onnx",
        "min_bytes": 4_000_000,
    },
}

BG_MODELS = {"u2net (quality)": "u2net", "u2netp (fast)": "u2netp"}
COLOR_MODELS = {"Standard (57 MB)": "ddcolor_int8", "HD (220 MB)": "ddcolor_fp32"}
FACE_MODELS = {"GFPGAN 1.4 (340 MB)": "gfpgan", "CodeFormer (377 MB)": "codeformer"}

# Output size choices (AI HD Scaler). Long side in px is in TARGET_LONG_SIDE.
TARGETS = {
    "Scale factor (2x/3x/4x)": "scale",
    "HD 1080p (1920 px)": "hd",
    "QHD 1440p (2560 px)": "qhd",
    "4K UHD (3840 px)": "4k",
    "8K UHD (7680 px)": "8k",
    "Custom long side": "custom",
}
TARGET_LONG_SIDE = {"hd": 1920, "qhd": 2560, "4k": 3840, "8k": 7680}
MAX_AI_FACTOR = 16.0  # two 4x passes at most

# label -> asset key. All three are native 4x models.
UPSCALE_MODELS = {
    "Photo (best quality)": "esrgan",
    "Anime / illustration": "esrgan_anime",
    "General (fast, light)": "general_v3",
}
