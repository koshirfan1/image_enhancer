import platform
import psutil

print("OS:", platform.platform())
print("CPU:", platform.processor())
print("CPU cores (physical/logical):", psutil.cpu_count(logical=False), "/", psutil.cpu_count())
vm = psutil.virtual_memory()
print("RAM total GB:", round(vm.total / 1024**3, 1))
print("RAM free GB:", round(vm.available / 1024**3, 1))
du = psutil.disk_usage("C:\\")
print("Disk C: free GB:", round(du.free / 1024**3, 1))

try:
    import torch
    print("torch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print("GPU:", p.name)
        print("VRAM GB:", round(p.total_memory / 1024**3, 1))
        print("CUDA build:", torch.version.cuda)
except Exception as e:
    print("torch check failed:", e)

try:
    import onnxruntime as ort
    print("onnxruntime providers:", ort.get_available_providers())
except Exception as e:
    print("onnxruntime check failed:", e)
