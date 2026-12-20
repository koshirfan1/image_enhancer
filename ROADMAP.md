# Roadmap

Rule: har step ke baad app chala kar check karein, phir agla step.

## v2 (done)
- [x] AI upscale 2x/3x/4x (Real-ESRGAN), auto tile / FP16 / OOM retry
- [x] Face restore (GFPGAN)
- [x] Old photo restore (scratches, JPEG fix, auto levels)
- [x] Background remove (U2-Net)
- [x] Before/After slider + zoom
- [x] Presets

## v3 (done, test karna baaki)
- [x] Step 1: Batch processing (tab, folder/upload, ZIP, per-file error isolation)
- [x] Step 2: Alag models (Photo / Anime 6B / General v3 fast) + illustration hint + Anime preset
- [x] Step 3: Colorize (DDColor-tiny ONNX, Standard/HD, strength slider, B&W hint, "B&W to color" preset)
- [x] Step 4: History + compare any two results (disk history, settings diff, restore settings)

## Baad mein
- CodeFormer, BiRefNet cutout + manual brush, video/GIF, desktop app (pywebview/PyInstaller),
  custom presets save/load, output options (EXIF/DPI), crop-region enhance, onnxruntime-gpu.
