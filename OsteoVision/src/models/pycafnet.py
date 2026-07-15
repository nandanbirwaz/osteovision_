"""
PyCAFNet — Pyramid Cross-scale Attention Fusion Network.

A CNN backbone extracts a feature pyramid at four scales (1/4 .. 1/32 of the
input). Each level is projected to a common dimension, tokenised, and passed
through a cross-scale multi-head attention block so fine trabecular texture
and coarse bone-shape context can attend to each other. A learned gate then
adaptively fuses the per-level descriptors before classification.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_bn_relu(in_ch, out_ch, k=3, s=1, p=1):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, k, s, p, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.short = None
        if stride != 1 or in_ch != out_ch:
            self.short = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x):
        identity = x if self.short is None else self.short(x)
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + identity)


class CrossScaleAttention(nn.Module):
    """Tokens pooled from every pyramid level attend to tokens of all levels."""

    def __init__(self, dim, num_heads=4, num_levels=4, grid=7):
        super().__init__()
        self.grid = grid
        self.num_levels = num_levels
        self.level_embed = nn.Parameter(torch.zeros(num_levels, dim))
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim)
        )
        nn.init.trunc_normal_(self.level_embed, std=0.02)

    def forward(self, feats):
        # feats: list of (B, C, H, W), one tensor per pyramid level
        tokens = []
        for i, f in enumerate(feats):
            t = F.adaptive_avg_pool2d(f, self.grid)      # B, C, g, g
            t = t.flatten(2).transpose(1, 2)             # B, g*g, C
            tokens.append(t + self.level_embed[i])
        x = torch.cat(tokens, dim=1)                     # B, L*g*g, C
        h = self.norm1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        x = x + self.mlp(self.norm2(x))
        n = self.grid * self.grid
        return [x[:, i * n:(i + 1) * n].mean(dim=1) for i in range(len(feats))]


class PyCAFNet(nn.Module):
    def __init__(self, num_classes=3, dim=128, pretrained=False, imagenet=False):
        super().__init__()
        self.pretrained = pretrained
        if pretrained:
            # ImageNet-pretrained ResNet18 backbone; its 4 stages emit the same
            # channel widths (64/128/256/512) as the from-scratch pyramid, so the
            # cross-scale attention + fusion head below are unchanged.
            from torchvision.models import ResNet18_Weights, resnet18
            weights = ResNet18_Weights.IMAGENET1K_V1 if imagenet else None
            bb = resnet18(weights=weights)
            self.stem = nn.Sequential(bb.conv1, bb.bn1, bb.relu, bb.maxpool)
            self.stage1, self.stage2 = bb.layer1, bb.layer2
            self.stage3, self.stage4 = bb.layer3, bb.layer4
        else:
            self.stem = nn.Sequential(
                conv_bn_relu(3, 32, k=7, s=2, p=3),
                nn.MaxPool2d(3, 2, 1),
            )
            self.stage1 = nn.Sequential(ResidualBlock(32, 64), ResidualBlock(64, 64))
            self.stage2 = nn.Sequential(ResidualBlock(64, 128, 2), ResidualBlock(128, 128))
            self.stage3 = nn.Sequential(ResidualBlock(128, 256, 2), ResidualBlock(256, 256))
            self.stage4 = nn.Sequential(ResidualBlock(256, 512, 2), ResidualBlock(512, 512))
        self.lateral = nn.ModuleList(
            [nn.Conv2d(c, dim, 1) for c in (64, 128, 256, 512)]
        )
        self.csa = CrossScaleAttention(dim, num_heads=4, num_levels=4)
        self.fuse_gate = nn.Linear(dim * 4, 4)
        self.head = nn.Sequential(
            nn.LayerNorm(dim), nn.Dropout(0.3), nn.Linear(dim, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        c1 = self.stage1(x)
        c2 = self.stage2(c1)
        c3 = self.stage3(c2)
        c4 = self.stage4(c3)
        feats = [lat(c) for lat, c in zip(self.lateral, (c1, c2, c3, c4))]
        pooled = self.csa(feats)                          # list of (B, dim)
        cat = torch.cat(pooled, dim=1)
        w = torch.softmax(self.fuse_gate(cat), dim=1)     # B, 4
        fused = sum(w[:, i:i + 1] * pooled[i] for i in range(4))
        return self.head(fused)

    def gradcam_target(self):
        """Layer whose activations Grad-CAM should use (B, 512, 7, 7)."""
        return self.stage4
