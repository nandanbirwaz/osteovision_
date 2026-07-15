"""
MSViTAFF — Multi-Scale Vision Transformer with Adaptive Feature Fusion.

Two lightweight ViT branches process the X-ray at different patch sizes:
a fine branch (16x16 patches, 196 tokens) that captures trabecular texture
and a coarse branch (32x32 patches, 49 tokens) that captures global bone
shape/density. An Adaptive Feature Fusion (AFF) gate learns, per image, how
much to trust each scale before the classifier head.
"""

import torch
import torch.nn as nn


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0, drop=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=drop, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(drop),
            nn.Linear(hidden, dim), nn.Dropout(drop),
        )

    def forward(self, x):
        h = self.norm1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.mlp(self.norm2(x))


class ViTBranch(nn.Module):
    def __init__(self, img_size=224, patch=16, dim=192, depth=4, num_heads=3):
        super().__init__()
        assert img_size % patch == 0
        self.grid = img_size // patch
        num_patches = self.grid * self.grid
        self.proj = nn.Conv2d(3, dim, kernel_size=patch, stride=patch)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, dim))
        self.blocks = nn.ModuleList(
            [TransformerBlock(dim, num_heads) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(dim)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, x):
        x = self.proj(x).flatten(2).transpose(1, 2)       # B, N, dim
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], dim=1) + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)                               # B, N+1, dim


class MSViTAFF(nn.Module):
    def __init__(self, num_classes=3, img_size=224, dim=192,
                 pretrained=False, imagenet=False):
        super().__init__()
        self.pretrained = pretrained
        if pretrained:
            # ImageNet-pretrained ViT-Small branches (patch16 fine, patch32 coarse)
            # from timm; the Adaptive Feature Fusion gate + head are unchanged.
            import timm
            self.fine = timm.create_model(
                "vit_small_patch16_224", pretrained=imagenet, num_classes=0)
            self.coarse = timm.create_model(
                "vit_small_patch32_224", pretrained=imagenet, num_classes=0)
            self._prefix = self.fine.num_prefix_tokens  # 1 (CLS)
            self._grid = self.fine.patch_embed.grid_size  # (14, 14)
            dim = self.fine.num_features                  # 384
        else:
            self.fine = ViTBranch(img_size, patch=16, dim=dim, depth=4)
            self.coarse = ViTBranch(img_size, patch=32, dim=dim, depth=4)
        self.aff = nn.Sequential(
            nn.Linear(dim * 2, dim), nn.GELU(), nn.Linear(dim, 2)
        )
        self.head = nn.Sequential(
            nn.LayerNorm(dim), nn.Dropout(0.3), nn.Linear(dim, num_classes)
        )

    @staticmethod
    def _descriptor(tokens):
        # combine CLS token with the mean of patch tokens
        return tokens[:, 0] + tokens[:, 1:].mean(dim=1)

    def _tokens(self, branch, x):
        if self.pretrained:
            return branch.forward_features(x)   # (B, N+1, 384)
        return branch(x)                        # (B, N+1, dim)

    def forward(self, x):
        f = self._descriptor(self._tokens(self.fine, x))
        c = self._descriptor(self._tokens(self.coarse, x))
        w = torch.softmax(self.aff(torch.cat([f, c], dim=1)), dim=1)  # B, 2
        fused = w[:, 0:1] * f + w[:, 1:2] * c
        return self.head(fused)

    def _branch_reshape(self, branch):
        """Return a fn that reshapes a branch's token sequence to (B, C, gh, gw)."""
        def reshape(tokens):
            b, _, d = tokens.shape
            if self.pretrained:
                p = branch.num_prefix_tokens
                gh, gw = branch.patch_embed.grid_size
            else:
                p, gh, gw = 1, branch.grid, branch.grid
            return tokens[:, p:p + gh * gw].reshape(b, gh, gw, d).permute(0, 3, 1, 2)
        return reshape

    def gradcam_targets(self):
        """Grad-CAM hook points. The pretrained model combines BOTH branches so
        the heatmap is never blank (the fine branch alone can yield no signal on
        ~30% of images); the from-scratch model uses the fine branch only."""
        if self.pretrained:
            return [(self.fine.blocks[-1], self._branch_reshape(self.fine)),
                    (self.coarse.blocks[-1], self._branch_reshape(self.coarse))]
        return [(self.fine.blocks[-1], self._branch_reshape(self.fine))]

    # kept for backward compatibility (single-target callers)
    def gradcam_target(self):
        return self.fine.blocks[-1]

    def gradcam_reshape(self, tokens):
        return self._branch_reshape(self.fine)(tokens)
