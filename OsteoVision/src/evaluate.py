"""Evaluate a trained checkpoint: confusion matrix, ROC curves, full report.

Usage:
    python src/evaluate.py --weights weights/pycafnet.pt --data dataset
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (accuracy_score, auc, classification_report,
                             confusion_matrix, roc_curve)
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader

from src.dataset import build_datasets
from src.models import build_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default=str(ROOT / "dataset"))
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.weights, map_location=device, weights_only=True)
    classes, name = ckpt["classes"], ckpt["model"]
    model = build_model(name, num_classes=len(classes),
                        pretrained=ckpt.get("pretrained", False),
                        imagenet=False).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    _, _, test_ds, ds_classes = build_datasets(args.data, ckpt.get("img_size", 224))
    if ds_classes != classes:
        print(f"WARNING: dataset classes {ds_classes} != checkpoint classes {classes}")
    loader = DataLoader(test_ds, batch_size=args.batch_size)

    probs, labels = [], []
    with torch.no_grad():
        for x, y in loader:
            probs.append(torch.softmax(model(x.to(device)), 1).cpu().numpy())
            labels.append(y.numpy())
    probs = np.concatenate(probs)
    labels = np.concatenate(labels)
    preds = probs.argmax(1)

    acc = accuracy_score(labels, preds)
    report = classification_report(labels, preds, target_names=classes, digits=4)
    print(f"Test accuracy: {acc:.4f}\n{report}")

    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)

    # confusion matrix
    cm = confusion_matrix(labels, preds)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=30)
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Predicted"), ax.set_ylabel("True")
    ax.set_title(f"{name} — Confusion Matrix (acc {acc:.2%})")
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(out / f"{name}_confusion_matrix.png", dpi=150)

    # one-vs-rest ROC curves + AUC per class
    y_bin = label_binarize(labels, classes=range(len(classes)))
    if len(classes) == 2:
        y_bin = np.hstack([1 - y_bin, y_bin])
    fig, ax = plt.subplots(figsize=(6, 5))
    auc_per_class = {}
    for i, cls in enumerate(classes):
        fpr, tpr, _ = roc_curve(y_bin[:, i], probs[:, i])
        auc_per_class[cls] = float(auc(fpr, tpr))
        ax.plot(fpr, tpr, label=f"{cls} (AUC {auc_per_class[cls]:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("False positive rate"), ax.set_ylabel("True positive rate")
    ax.set_title(f"{name} — ROC curves")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / f"{name}_roc.png", dpi=150)

    # precision / recall / F1 (per class, macro, weighted) + macro ROC-AUC
    per_class = classification_report(labels, preds, target_names=classes,
                                      digits=4, output_dict=True, zero_division=0)
    macro_auc = float(np.mean(list(auc_per_class.values())))
    metrics = {
        "model": name,
        "classes": classes,
        "test_accuracy": float(acc),
        "precision_macro": float(per_class["macro avg"]["precision"]),
        "recall_macro": float(per_class["macro avg"]["recall"]),
        "f1_macro": float(per_class["macro avg"]["f1-score"]),
        "f1_weighted": float(per_class["weighted avg"]["f1-score"]),
        "roc_auc_macro": macro_auc,
        "roc_auc_per_class": auc_per_class,
        "per_class": {c: {k: float(v) for k, v in per_class[c].items()}
                      for c in classes},
        "confusion_matrix": cm.tolist(),
        # kept for backward compatibility with earlier runs
        "test_acc": float(acc),
    }
    with open(out / f"{name}_eval.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n--- {name} summary ---")
    print(f"Accuracy      : {acc:.4f}")
    print(f"F1 (macro)    : {metrics['f1_macro']:.4f}")
    print(f"F1 (weighted) : {metrics['f1_weighted']:.4f}")
    print(f"ROC-AUC(macro): {macro_auc:.4f}")
    for c in classes:
        print(f"  {c:14s} F1={per_class[c]['f1-score']:.4f}  "
              f"AUC={auc_per_class[c]:.4f}")
    print(f"Plots and metrics saved to {out}")


if __name__ == "__main__":
    main()
