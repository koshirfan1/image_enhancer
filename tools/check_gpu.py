"""Quick GPU/torch check. Run: python image_enhancer/tools/check_gpu.py"""
import sys

print("python:", sys.version.split()[0])
try:
    import torch

    print("torch:", torch.__version__)
    print("cuda available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print("gpu:", p.name, f"{p.total_memory / 1024**3:.1f} GB")
        print("cuda build:", torch.version.cuda)
        free, total = torch.cuda.mem_get_info()
        print(f"vram free: {free / 1024**3:.1f} / {total / 1024**3:.1f} GB")
except Exception as e:  # noqa: BLE001
    print("torch error:", e)

for name in ("cv2", "onnxruntime", "streamlit", "PIL", "numpy", "pandas"):
    try:
        mod = __import__(name)
        print(f"{name}:", getattr(mod, "__version__", "ok"))
    except Exception as e:  # noqa: BLE001
        print(f"{name}: MISSING ({e})")

try:
    import onnxruntime as ort

    print("onnx providers:", ort.get_available_providers())
except Exception:  # noqa: BLE001
    pass
