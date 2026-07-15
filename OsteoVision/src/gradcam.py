"""Grad-CAM (Gradient-weighted Class Activation Mapping) for both models.

Works on convolutional feature maps (PyCAFNet stage4) and on transformer
token sequences (MSViTAFF fine branch) via each model's `gradcam_target()`
hook point and optional `gradcam_reshape()` transform.
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F


class GradCAM:
    """Grad-CAM over one or more target layers.

    Multiple targets (e.g. the two branches of MSViTAFF) are each turned into a
    CAM, normalised to [0, 1], and summed. This keeps the heatmap from ever
    going blank when one branch happens to yield no positive signal — the other
    branch still contributes.
    """

    def __init__(self, model, targets):
        # targets: list of (target_layer, reshape_transform_or_None)
        self.model = model
        self._slots = []
        for layer, reshape in targets:
            slot = {"act": None, "grad": None, "reshape": reshape}
            layer.register_forward_hook(self._make_fwd(slot))
            layer.register_full_backward_hook(self._make_bwd(slot))
            self._slots.append(slot)

    @staticmethod
    def _make_fwd(slot):
        def hook(module, inputs, output):
            slot["act"] = output
        return hook

    @staticmethod
    def _make_bwd(slot):
        def hook(module, grad_input, grad_output):
            slot["grad"] = grad_output[0]
        return hook

    def __call__(self, x, class_idx=None):
        """x: (1, 3, H, W) tensor. Returns (cam HxW float in [0,1], probs)."""
        self.model.eval()
        self.model.zero_grad()
        logits = self.model(x)
        probs = torch.softmax(logits, dim=1).detach().cpu().numpy()[0]
        if class_idx is None:
            class_idx = int(logits.argmax(1).item())
        logits[0, class_idx].backward()

        combined = None
        for slot in self._slots:
            act, grad = slot["act"], slot["grad"]
            if act is None or grad is None:
                continue
            if slot["reshape"] is not None:
                act = slot["reshape"](act)
                grad = slot["reshape"](grad)
            weights = grad.mean(dim=(2, 3), keepdim=True)           # 1, C, 1, 1
            cam = F.relu((weights * act).sum(dim=1, keepdim=True))  # 1, 1, h, w
            cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear",
                                align_corners=False)[0, 0]
            cam = cam - cam.min()
            if cam.max() > 0:                # per-branch normalise before summing
                cam = cam / cam.max()
            combined = cam if combined is None else combined + cam

        if combined is None:
            combined = torch.zeros(x.shape[-2:], device=x.device)
        cam = combined.detach().cpu().numpy()
        cam -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()
        return cam, probs


def make_gradcam(model):
    if hasattr(model, "gradcam_targets"):
        targets = model.gradcam_targets()
    else:
        reshape = getattr(model, "gradcam_reshape", None)
        targets = [(model.gradcam_target(), reshape)]
    return GradCAM(model, targets)


def overlay_heatmap(image_bgr, cam, alpha=0.45):
    """Blend a Grad-CAM map onto an image. image_bgr: HxWx3 uint8."""
    cam = cv2.resize(cam, (image_bgr.shape[1], image_bgr.shape[0]))
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    return cv2.addWeighted(image_bgr, 1 - alpha, heat, alpha, 0)
