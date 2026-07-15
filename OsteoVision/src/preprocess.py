"""Preprocessing module — converts a raw X-ray into the binarized form the
models were trained on.

The training dataset consists of ROI-extracted lumbar (L1-L4) images that were
binarized: every pixel is either black (background / low-density) or white
(bone dense enough to pass the threshold). A raw grayscale radiograph looks
nothing like that, so an upload must be put through the same transformation
before it reaches the network.

Pipeline:  grayscale -> denoise -> CLAHE contrast enhancement -> Otsu threshold

Images that are already binary (i.e. dataset images) are passed through
untouched, so existing behaviour is unchanged.
"""

import cv2
import numpy as np
from PIL import Image

# an image with at most this many distinct gray levels is treated as binary
_BINARY_MAX_LEVELS = 4
# ...or if this fraction of pixels are already pure black / pure white
_BINARY_PURE_FRAC = 0.95


def is_binary(pil_img) -> bool:
    """True if the image already looks binarized (a dataset-style image)."""
    a = np.array(pil_img.convert("L"))
    if len(np.unique(a)) <= _BINARY_MAX_LEVELS:
        return True
    pure = ((a == 0) | (a == 255)).mean()
    return pure >= _BINARY_PURE_FRAC


def binarize_xray(pil_img) -> Image.Image:
    """Binarize a raw grayscale radiograph the way the training data was made."""
    gray = np.array(pil_img.convert("L"))

    # mild denoise so the threshold does not chase sensor noise
    gray = cv2.medianBlur(gray, 3)

    # CLAHE lifts local trabecular contrast before thresholding
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    # Otsu picks the split between dense bone (white) and everything else
    _, binary = cv2.threshold(gray, 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return Image.fromarray(binary).convert("RGB")


def prepare_for_model(pil_img):
    """Return (image_for_model, was_binarized).

    Already-binary images are returned unchanged; raw X-rays are binarized.
    """
    if is_binary(pil_img):
        return pil_img.convert("RGB"), False
    return binarize_xray(pil_img), True
