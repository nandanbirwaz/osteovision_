# OsteoVision — AI-Based Osteoporosis Detection

Deep learning system for detecting osteoporosis from spinal X-ray images using
two custom architectures — **PyCAFNet** (Pyramid Cross-scale Attention Fusion
Network, ~11.4M params) and **MSViTAFF** (Multi-Scale Vision Transformer with
Adaptive Feature Fusion, ~4.4M params) — with **Grad-CAM** explainability,
served through a **Flask** web application.

Classes are auto-detected from the dataset folders, so the same code works for
2 classes (Normal / Osteoporosis) or 3 (Normal / Osteopenia / Osteoporosis).

## Project structure

```
OsteoVision/
├── app.py                  # Flask web application
├── requirements.txt
├── dataset/                # put your X-ray dataset here (see dataset/README.md)
├── weights/                # trained checkpoints (pycafnet.pt, msvitaff.pt)
├── outputs/                # training curves, confusion matrix, ROC, metrics
├── notebooks/
│   └── OsteoVision_Colab_Training.ipynb   # free-GPU training on Google Colab
├── src/
│   ├── models/
│   │   ├── pycafnet.py     # Pyramid Cross-scale Attention Fusion Network
│   │   └── msvitaff.py     # Multi-Scale ViT with Adaptive Feature Fusion
│   ├── dataset.py          # loading, augmentation, auto class detection
│   ├── train.py            # training script
│   ├── evaluate.py         # confusion matrix, ROC-AUC, classification report
│   └── gradcam.py          # Grad-CAM for CNN + ViT
├── templates/              # login, upload, report, history pages
└── static/                 # CSS, JS, uploaded images, heatmaps
```

## 1. Setup

```powershell
pip install -r requirements.txt
```

## 2. Add the dataset

Copy your Kaggle X-ray dataset into `dataset/` with one folder per class:

```
dataset/Normal/...  dataset/Osteopenia/...  dataset/Osteoporosis/...
```

(Pre-split `train/val/test` layouts also work — see `dataset/README.md`.)

## 3. Train

**Locally (CPU works, just slower):**

```powershell
python src/train.py --model pycafnet --data dataset --epochs 20
python src/train.py --model msvitaff --data dataset --epochs 20
```

**On Google Colab (recommended — free GPU):** open
`notebooks/OsteoVision_Colab_Training.ipynb` in Colab, enable a GPU runtime
(Runtime → Change runtime type → T4 GPU), and follow the cells. Download the
resulting `weights/*.pt` files back into this project's `weights/` folder.

Best checkpoints are saved to `weights/<model>.pt`; training curves and
metrics land in `outputs/`.

## 4. Evaluate (report figures)

```powershell
python src/evaluate.py --weights weights/pycafnet.pt --data dataset
python src/evaluate.py --weights weights/msvitaff.pt --data dataset
```

Produces `outputs/<model>_confusion_matrix.png`, `outputs/<model>_roc.png`,
and `outputs/<model>_eval.json` — ready for the Phase-II report.

## 5. Run the web app

```powershell
python app.py
```

Open http://127.0.0.1:5000 — log in with the default credentials
**doctor / osteo123**, upload a spinal X-ray, and view:

- primary classification with confidence score,
- per-class probability bars from **both** models,
- Grad-CAM heatmaps showing which vertebral regions drove each prediction,
- analysis history (stored in `osteovision.db`, SQLite).

## Useful training flags

| Flag | Default | Notes |
|------|---------|-------|
| `--epochs` | 20 | 15–30 is a good range |
| `--batch-size` | 16 | raise to 32/64 on GPU |
| `--lr` | 3e-4 | AdamW + cosine schedule |
| `--img-size` | 224 | keep 224 (must be divisible by 32) |

Class imbalance (fewer Osteopenia samples) is handled automatically with
class-weighted cross-entropy.
