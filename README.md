# Bilingual Signboard Text Recognition: YOLO26 + VietOCR

[![CI](https://github.com/anhvinh205/scene-text-recognition./actions/workflows/ci.yml/badge.svg)](https://github.com/anhvinh205/scene-text-recognition./actions)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

End-to-end bilingual Vietnamese–English signboard text recognition: **YOLO26** detects text regions (`imgsz=960`) and **SignboardReader** (`VGG19-BN + BiGRU + Attention GRU`, compatible with VietOCR `vgg_seq2seq` weights) transcribes accented Vietnamese, mixed-case English, digits, and punctuation.

```text
image -> YOLO26 text detector -> word crops -> SignboardReader (vgg_seq2seq) -> text + bounding boxes
```

## Requirements

- Python 3.10 or newer.
- A CUDA-capable NVIDIA GPU is recommended for training (e.g., Google Colab T4 GPU).
- `SignboardText` dataset + pretrained `vgg_seq2seq.pth` placed under `data/signboardtext/`.
- Docker Desktop (optional, for the containerized FastAPI service).

## Local installation (Windows PowerShell / CMD)

```powershell
git clone "https://github.com/anhvinh205/scene-text-recognition..git"
Set-Location ".\scene-text-recognition."
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[all]"
```

## Prepare SignboardText data

Place `annotations.json`, `annotations_line.json`, `SignboardText.zip` (or extracted `images/`), and `vgg_seq2seq.pth` in `data/signboardtext/`, or pass the Drive export ZIP parts directly:

```powershell
scenetext prepare-data
# or directly from Drive ZIP archives:
# scenetext prepare-data --archives path\to\part1.zip path\to\part2.zip
```

This generates scene-disjoint `train/val/test` splits under `data/signboard/word/` and `data/signboard/line/`.

## Train on GPU (or Google Colab)

1. **Train the YOLO26 detector** (starts from `yolo26m.pt`, saves to `runs/signboard/detect/train/weights/best.pt`):
   ```powershell
   scenetext train-det --device auto
   ```
2. **Fine-tune SignboardReader** (starts from `data/signboardtext/vgg_seq2seq.pth`, saves to `runs/signboard/recognition/best.pt`):
   ```powershell
   scenetext train-rec --device auto
   ```

## Evaluate

```powershell
scenetext eval-det --split test
scenetext eval-rec --split test
scenetext eval-e2e --split test --iou 0.5
```

## Predict, Serve API, and Streamlit Demo

Checkpoints configured in `configs/pipeline.yaml`:
- `detector_weights: runs/signboard/detect/train/weights/best.pt`
- `recognizer_weights: runs/signboard/recognition/best.pt`

Run OCR on a single image:
```powershell
scenetext predict .\path\to\signboard.jpg --text --output .\prediction.png
```

Start the FastAPI service:
```powershell
$env:SCENETEXT_API_KEY = "replace-this-with-a-private-key"
scenetext serve
```

Start the Streamlit web demo:
```powershell
streamlit run app/streamlit_app.py
```

Run with Docker (CPU):
```powershell
$env:SCENETEXT_API_KEY = "replace-this-with-a-private-key"
docker compose up --build -d
```

## Project layout

```text
configs/                Data, detector, recognizer, and pipeline configs (SignboardText)
src/scenetext/data/     SignboardText importer, annotation types, crops, splits, YOLO formatter
src/scenetext/models/   SignboardReader (VGG19 + BiGRU + Attention GRU)
src/scenetext/detection/ YOLO26 training and evaluation
src/scenetext/recognition/ SignboardReader fine-tuning, evaluation, and metrics
src/scenetext/evaluation/ End-to-end IoU + case-sensitive Unicode evaluation
src/scenetext/pipeline.py End-to-end OCR pipeline and reading-order grouping
src/scenetext/serving/  FastAPI application
app/streamlit_app.py    Streamlit demo ("Đọc biển quảng cáo Anh–Việt")
tests/                  Automated tests
```

## Development and tests

```powershell
pytest
ruff check src tests app
```

## License

MIT. See [LICENSE](LICENSE).
