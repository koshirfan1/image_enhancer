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

## Quality plan (AI HD Scaler)
- [x] Phase A: target size (HD/QHD/4K/8K/custom), 2-pass, auto-tune, feathered tiles, AI strength, grain, luminance-only sharpen
- [x] Phase B: model zoo (spandrel: UltraSharp, SwinIR x4/x2, BSRGAN, x2plus + models/zoo/ local files)
- [x] Phase C: quality tiers (Fast/Balanced/Max), self-ensemble (TTA x4/x8)
- [x] Phase D: CodeFormer for faces (fidelity slider, non-commercial license)
- [x] Phase E: benchmark tab (contact sheet, time, PSNR/SSIM) + app smoke test

## Baad mein
- CodeFormer, BiRefNet cutout + manual brush, video/GIF, desktop app (pywebview/PyInstaller),
  custom presets save/load, output options (EXIF/DPI), crop-region enhance, onnxruntime-gpu.
