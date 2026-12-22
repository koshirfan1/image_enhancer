# Local Image Enhancer

Real-ESRGAN AI upscaling + face restore (GFPGAN) + old photo restore + background remove,
before/after slider with zoom. Sab kuch local PC par chalta hai.

## Features

| Feature | Kaise kaam karta hai |
|---|---|
| AI upscale 2x/3x/4x | Real-ESRGAN x4plus, tiled (6 GB VRAM ke liye), tiles ke jorr seamless (feathered blending) |
| AI HD Scaler | Output size seedha chunein: 1080p / 1440p / 4K / 8K / custom. Zaroorat ho to 2 pass (16x tak). Auto-tune image dekh kar model + denoise + JPEG fix chunta hai |
| Natural look | AI strength (plain upscale se mix, "plastic" look kam), natural film grain, luminance-only sharpen (rang ke kinaray nahi) |
| Speed | Auto tile (free VRAM se), auto FP16 (NaN aaye to FP32), OOM par khud chhota tile |
| Face restore | YuNet detection + GFPGAN v1.4 (ONNX), strength slider |
| Old photo restore | Scratch removal, JPEG artifact fix, auto levels (faded colors) |
| Colorize | B&W/sepia photo mein rang (DDColor-tiny ONNX), strength slider |
| Batch | Poora folder/uploads ek saath, ZIP, har file ka alag error |
| Models | Photo / Anime / General(fast) upscale models |
| History + Compare | Har result disk par save (aakhri 30), koi bhi do ko slider mein compare, settings ka farq, "Set" se settings wapas |
| Background remove | U2-Net (ONNX): transparent / white / black / custom color |
| Viewer | Before/After slider, scroll zoom (32x), drag pan, double-click zoom |
| Presets | Photo, Old/damaged photo, Portrait, Product cutout, Fast preview |

## Folder structure

```
image_enhancer/
├── app.py            entry point (streamlit run app.py)
├── config.py         paths, constants, model URLs
├── requirements.txt
├── core/             UI se independent logic
│   ├── model.py        RRDBNet architecture
│   ├── weights.py      device + ESRGAN load
│   ├── downloads.py    model downloader
│   ├── registry.py     models ek baar load, phir cache
│   ├── upscaler.py     tiled upscale, auto tile/FP16/OOM retry
│   ├── restore.py      scratches, JPEG fix, auto levels
│   ├── faces.py        GFPGAN face restore
│   ├── background.py   U2-Net background removal
│   ├── filters.py      denoise, sharpen, CLAHE, saturation
│   ├── target.py       output size planning (HD/4K/8K, passes)
│   ├── history.py      results ka disk history + diff
│   ├── pipeline.py     Settings + enhance() + save
├── ui/
│   ├── sidebar.py      controls + presets
│   ├── compare.py      slider/zoom viewer
│   ├── history.py      History + Compare tab
│   └── results.py      tabs + downloads
├── tests/            pytest
├── tools/            check_pc.py
├── models/           downloaded weights (auto)
├── input/  output/  history/
└── _legacy/          purani files
```

Pipeline order: auto-tune -> old photo restore -> denoise -> colorize -> AI upscale (1-2 pass) -> face restore -> filters + grain -> background.

## Setup (sirf ek baar)

```
cd "C:\Users\CHAND COMPUTER\Desktop\image_enhancer"
pip uninstall -y torch torchvision
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"
```

Last command `True` de to GPU mil gaya.

## Run

```
streamlit run app.py
```

Models pehli baar use par khud download hote hain (`models/` mein):
ESRGAN ~65 MB (anime ~17 MB, general ~5 MB), GFPGAN ~340 MB, colorize ~57 MB (HD ~220 MB),
background ~170 MB (u2net) ya ~5 MB (u2netp).

## Model zoo (optional extra upscalers)

```
pip install torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements-zoo.txt
```

Order zaroori hai: seedha `pip install spandrel` GPU torch ko CPU wale se replace kar sakta hai.
Dropdown mein `[zoo]` models pehli baar use par download hote hain (4x-UltraSharp sirf non-commercial).
Apni `.pth` / `.safetensors` upscaler files `models/zoo/` mein daalein.

## Tests

```
pytest tests
```

## Optional: GFPGAN / background GPU par

Abhi `onnxruntime` CPU par chalta hai (chehra 1-2 sec lagta hai, theek hai). GPU ke liye:

```
pip uninstall -y onnxruntime
pip install onnxruntime-gpu
```

(CUDA 12 + cuDNN 9 chahiye. Na chale to wapas `pip install onnxruntime`.)

## Tips (GTX 1660, 6 GB VRAM)

- Tile "Auto" rakhein, wahi sab se tez hai.
- Old photo: preset "Old / damaged photo" try karein, phir scratch sensitivity tweak karein.
- Chehra bohot "plastic" lage to Face strength 0.5-0.7 karein.
- Background kinare kharab lagein to Edge softness badha/ghata kar dekhein.
