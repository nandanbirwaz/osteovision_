"""Train PyCAFNet or MSViTAFF on the OsteoVision X-ray dataset.

Usage:
    python src/train.py --model pycafnet --data dataset --epochs 20
    python src/train.py --model msvitaff --data dataset --epochs 20

Saves the best checkpoint to weights/<model>.pt and training curves +
metrics to outputs/.
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report
from torch.utils.data import DataLoader

from src.dataset import build_datasets, get_targets
from src.models import MODEL_NAMES, build_model


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, preds, labels = 0.0, [], []
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            preds.append(out.argmax(1).cpu().numpy())
            labels.append(y.cpu().numpy())
    preds, labels = np.concatenate(preds), np.concatenate(labels)
    return total_loss / len(labels), accuracy_score(labels, preds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODEL_NAMES, required=True)
    ap.add_argument("--data", default=str(ROOT / "dataset"))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--resume", default=None,
                    help="checkpoint to fine-tune from (e.g. weights/pycafnet.pt)")
    ap.add_argument("--label-smoothing", type=float, default=0.0,
                    help="label smoothing factor, e.g. 0.1 for fine-tuning")
    ap.add_argument("--pretrained", action="store_true",
                    help="use ImageNet-pretrained backbones (transfer learning)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    train_ds, val_ds, test_ds, classes = build_datasets(args.data, args.img_size)
    print(f"Classes: {classes}")
    print(f"Samples  train={len(train_ds)}  val={len(val_ds)}  test={len(test_ds)}")

    loader_kw = dict(batch_size=args.batch_size, num_workers=args.workers,
                     pin_memory=(device == "cuda"))
    train_loader = DataLoader(train_ds, shuffle=True, **loader_kw)
    val_loader = DataLoader(val_ds, **loader_kw)
    test_loader = DataLoader(test_ds, **loader_kw)

    # when resuming, match the checkpoint's architecture variant
    pretrained = args.pretrained
    if args.resume:
        prev = torch.load(args.resume, map_location=device, weights_only=True)
        pretrained = prev.get("pretrained", False)
    # load ImageNet weights only for a fresh pretrained run (not when resuming
    # our own checkpoint, which is loaded on top right after)
    model = build_model(args.model, num_classes=len(classes),
                        pretrained=pretrained,
                        imagenet=(pretrained and not args.resume)).to(device)
    if args.resume:
        model.load_state_dict(prev["state_dict"])
        print(f"Fine-tuning from {args.resume} "
              f"(pretrained={pretrained}, classes {prev.get('classes')})")
    elif pretrained:
        print("Using ImageNet-pretrained backbones (transfer learning)")
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Model: {args.model}  ({n_params:.1f}M parameters)")

    # class weights counter class imbalance (e.g. fewer Osteopenia samples)
    targets = get_targets(train_ds)
    counts = np.bincount(targets, minlength=len(classes)).astype(np.float64)
    weights = counts.sum() / (len(classes) * np.maximum(counts, 1))
    print(f"Class weights: {dict(zip(classes, np.round(weights, 3)))}")
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32, device=device),
        label_smoothing=args.label_smoothing,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    weights_dir = ROOT / "weights"
    outputs_dir = ROOT / "outputs"
    weights_dir.mkdir(exist_ok=True)
    outputs_dir.mkdir(exist_ok=True)
    ckpt_path = weights_dir / f"{args.model}.pt"

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_acc = 0.0
    if args.resume:
        # don't let a bad fine-tune epoch overwrite a better checkpoint
        _, best_acc = run_epoch(model, val_loader, criterion, device)
        print(f"Resumed model val acc: {best_acc:.4f} (new saves must beat this)")
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        va_loss, va_acc = run_epoch(model, val_loader, criterion, device)
        scheduler.step()
        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)
        marker = ""
        if va_acc > best_acc:
            best_acc = va_acc
            torch.save(
                {"model": args.model, "state_dict": model.state_dict(),
                 "classes": classes, "img_size": args.img_size,
                 "pretrained": pretrained},
                ckpt_path,
            )
            marker = "  * saved"
        print(f"Epoch {epoch:3d}/{args.epochs}  "
              f"train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
              f"val loss {va_loss:.4f} acc {va_acc:.4f} | "
              f"{time.time() - t0:.0f}s{marker}")

    # final test evaluation with the best checkpoint
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for x, y in test_loader:
            preds.append(model(x.to(device)).argmax(1).cpu().numpy())
            labels.append(y.numpy())
    preds, labels = np.concatenate(preds), np.concatenate(labels)
    report = classification_report(labels, preds, target_names=classes, digits=4)
    test_acc = accuracy_score(labels, preds)
    print(f"\nTest accuracy: {test_acc:.4f}\n{report}")

    with open(outputs_dir / f"{args.model}_metrics.json", "w") as f:
        json.dump({"model": args.model, "classes": classes,
                   "best_val_acc": best_acc, "test_acc": test_acc,
                   "history": history}, f, indent=2)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        epochs_x = range(1, args.epochs + 1)
        axes[0].plot(epochs_x, history["train_loss"], label="train")
        axes[0].plot(epochs_x, history["val_loss"], label="val")
        axes[0].set_title("Loss"), axes[0].set_xlabel("epoch"), axes[0].legend()
        axes[1].plot(epochs_x, history["train_acc"], label="train")
        axes[1].plot(epochs_x, history["val_acc"], label="val")
        axes[1].set_title("Accuracy"), axes[1].set_xlabel("epoch"), axes[1].legend()
        fig.suptitle(f"{args.model} training curves")
        fig.tight_layout()
        fig.savefig(outputs_dir / f"{args.model}_curves.png", dpi=150)
        print(f"Curves saved to outputs/{args.model}_curves.png")
    except Exception as e:  # plotting must never kill a finished training run
        print(f"Plotting skipped: {e}")

    print(f"Best checkpoint: {ckpt_path}")


if __name__ == "__main__":
    main()
