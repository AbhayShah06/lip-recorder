# ml: training and decoding

Python code for turning mouth video into text. Setup and the big picture are in the top-level [README](../README.md) and [docs/architecture.md](../docs/architecture.md). Model choice and licences are in [docs/models.md](../docs/models.md).

## Setup

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python export_onnx.py --download
.venv\Scripts\python doctor.py
```

## What is here

| File | Purpose |
|---|---|
| `mouth.py` | Finds the face with MediaPipe, levels it, crops the mouth to 96x96 grey. `--scale` is the crop width relative to eye distance (default 1.2). Try `python mouth.py clip.mp4` to preview. |
| `encoder.py`, `export_onnx.py` | The pretrained encoder (ONNX) and the script that downloads and patches it. |
| `extract_features.py` | Runs the encoder once per clip and caches the features. `--aug 3` also makes three augmented copies of each training clip. |
| `train_residual.py` | Trains the personal adapter. `--ens 5 --epochs 6 --aug 3 --drop 0.2` is what the app uses. |
| `refine.py` | The whole retrain: import live captures, label, extract, train, audit. |
| `ctc_lm.py`, `lm.py` | Word language model, beam search, and the phrase snap. |
| `audit.py` | Flags training clips whose label looks wrong. |
| `benchmark.py` | Zero-shot error rate of the pretrained model on your clips. |
| `doctor.py` | Health checks with a plain-language fix for each problem. |
| `dataset.py` | Reads `manifest.jsonl`. `--include-tags` picks `local-only`, `cloud-safe` or both. A cloud target refuses `local-only` data. |
| `exp_*.py`, `curve.py` | Experiment scripts, see [docs/experiments.md](../docs/experiments.md). |
| `train_adapter.py`, `train_finetune.py`, `adapter.py`, `recognizer.py` | Older training paths kept for reference. |

## Typical runs

```powershell
.venv\Scripts\python benchmark.py --splits val,test       # how good is the pretrained model on you
.venv\Scripts\python extract_features.py --aug 3          # crops and features, resumable
.venv\Scripts\python train_residual.py --fresh --aug 3 --drop 0.2 --ens 5 --epochs 6
.venv\Scripts\python doctor.py --quick
.venv\Scripts\python -m pytest tests -q
```

Everything reads and writes the active profile (`LIP_PROFILE_DIR`, or `profiles\<name>` via the app).

## Privacy

Trained models embed your training text and the features come from your face, so treat anything trained on `local-only` data as private. `models/` is excluded from git except `checksums.json`.

## Environment variables

`FFMPEG` (ffmpeg path), `LIP_PROFILE_DIR`, `LIP_PRETRAINED_DIR` (test override), `LIP_MAX_VIDEO_FRAMES` (default 36000), `LIP_CROP_DY` (experiment: shift the mouth up or down in the crop).
