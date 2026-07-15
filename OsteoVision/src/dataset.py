"""Dataset loading with automatic class detection and layout handling.

Supported layouts inside the data directory:

  1) Pre-split:            dataset/train/<class>/*.jpg, dataset/val|valid/..., dataset/test/...
  2) Flat class folders:   dataset/<class>/*.jpg   (auto split 70/15/15, stratified)

Class names are taken from the folder names, so the pipeline works equally
for 2 classes (Normal/Osteoporosis) or 3 (Normal/Osteopenia/Osteoporosis).
"""

from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from torch.utils.data import Subset
from torchvision import datasets, transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_transforms(img_size=224, train=False):
    ops = [
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((img_size, img_size)),
    ]
    if train:
        ops += [
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
        ]
    ops += [
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
    return transforms.Compose(ops)


def _find_dir(root, names):
    for n in names:
        d = root / n
        if d.is_dir():
            return d
    return None


def build_datasets(data_dir, img_size=224, seed=42):
    """Returns (train_ds, val_ds, test_ds, classes)."""
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root.resolve()}")

    train_tf = get_transforms(img_size, train=True)
    eval_tf = get_transforms(img_size, train=False)

    train_dir = _find_dir(root, ["train", "Train", "training"])
    if train_dir is not None:
        train_ds = datasets.ImageFolder(train_dir, transform=train_tf)
        classes = train_ds.classes
        val_dir = _find_dir(root, ["val", "valid", "validation", "Val"])
        test_dir = _find_dir(root, ["test", "Test", "testing"])

        val_ds = datasets.ImageFolder(val_dir, transform=eval_tf) if val_dir else None
        test_ds = datasets.ImageFolder(test_dir, transform=eval_tf) if test_dir else None

        if val_ds is None:
            # carve a stratified 10% validation split out of train
            eval_view = datasets.ImageFolder(train_dir, transform=eval_tf)
            targets = np.array(train_ds.targets)
            tr_idx, va_idx = train_test_split(
                np.arange(len(targets)), test_size=0.1,
                stratify=targets, random_state=seed,
            )
            train_ds = Subset(train_ds, tr_idx)
            val_ds = Subset(eval_view, va_idx)
        if test_ds is None:
            test_ds = val_ds
        return train_ds, val_ds, test_ds, classes

    # flat layout: class folders directly under root
    full_train = datasets.ImageFolder(root, transform=train_tf)
    full_eval = datasets.ImageFolder(root, transform=eval_tf)
    classes = full_train.classes
    targets = np.array(full_train.targets)
    idx = np.arange(len(targets))
    tr_idx, rest_idx = train_test_split(
        idx, test_size=0.3, stratify=targets, random_state=seed
    )
    va_idx, te_idx = train_test_split(
        rest_idx, test_size=0.5, stratify=targets[rest_idx], random_state=seed
    )
    return (
        Subset(full_train, tr_idx),
        Subset(full_eval, va_idx),
        Subset(full_eval, te_idx),
        classes,
    )


def get_targets(ds):
    """Class indices for a dataset that may be an ImageFolder or a Subset."""
    if isinstance(ds, Subset):
        base = np.array(ds.dataset.targets)
        return base[ds.indices]
    return np.array(ds.targets)
