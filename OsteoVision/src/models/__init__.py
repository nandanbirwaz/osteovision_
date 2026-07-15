from .pycafnet import PyCAFNet
from .msvitaff import MSViTAFF

MODEL_NAMES = ("pycafnet", "msvitaff")


def build_model(name, num_classes, pretrained=False, imagenet=False):
    """Build a model.

    pretrained : use the ImageNet backbone architecture variant.
    imagenet   : actually load ImageNet weights (True for training from scratch
                 of the head; False when a trained checkpoint will be loaded on top).
    """
    name = name.lower()
    if name == "pycafnet":
        return PyCAFNet(num_classes=num_classes, pretrained=pretrained, imagenet=imagenet)
    if name == "msvitaff":
        return MSViTAFF(num_classes=num_classes, pretrained=pretrained, imagenet=imagenet)
    raise ValueError(f"Unknown model '{name}'. Choose from {MODEL_NAMES}")
