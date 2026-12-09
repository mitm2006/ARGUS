"""Lightweight spatiotemporal models sized for 4 GB VRAM (AMP FP16)."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large
from torchvision.models.video import R2Plus1D_18_Weights, r2plus1d_18

_PRETRAINED_DIR = Path(__file__).resolve().parents[2] / "checkpoints" / "pretrained" / "hub"
if _PRETRAINED_DIR.exists():
    torch.hub.set_dir(str(_PRETRAINED_DIR))


class TemporalAttentionPool(nn.Module):
    """Learnable attention pooling over temporal sequence (B, T, D) -> (B, D)."""

    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.Tanh(),
            nn.Linear(embed_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(self.attn(x), dim=1)  # (B, T, 1)
        return (x * weights).sum(dim=1)


class MobileNetV3BiGRU(nn.Module):
    """MobileNetV3-Large spatial backbone + 2-layer BiGRU + attention pooling.

    Accepts input of shape (B, C, T, H, W) or (B, T, C, H, W).
    """

    def __init__(
        self,
        num_classes: int = 3,
        pretrained: bool = True,
        hidden_size: int = 256,
        dropout: float = 0.4,
    ) -> None:
        super().__init__()
        weights = MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        backbone = mobilenet_v3_large(weights=weights)
        self.features = backbone.features
        self.avgpool = backbone.avgpool
        feat_dim = 960

        self.temporal = nn.GRU(
            input_size=feat_dim,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.3,
        )
        self.pool = TemporalAttentionPool(hidden_size * 2)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size * 2),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, num_classes),
        )

    def set_backbone_trainable(self, trainable: bool) -> None:
        """Freeze or unfreeze the MobileNetV3 spatial feature extractor."""
        for p in self.features.parameters():
            p.requires_grad = trainable

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5:
            raise ValueError(f"Expected 5D tensor, got {x.shape}")
        # Support (B, C, T, H, W) natively by permuting to (B, T, C, H, W)
        if x.shape[1] == 3:
            x = x.permute(0, 2, 1, 3, 4)
        b, t, c, h, w = x.shape
        flat = x.reshape(b * t, c, h, w)
        feats = self.avgpool(self.features(flat)).flatten(1)  # (B*T, 960)
        seq = feats.view(b, t, -1)
        rnn_out, _ = self.temporal(seq)
        pooled = self.pool(rnn_out)
        return self.head(pooled)


class R2Plus1DClassifier(nn.Module):
    """Kinetics-400 pretrained R(2+1)D-18 fine-tuned for 3-class violence detection."""

    def __init__(
        self,
        num_classes: int = 3,
        pretrained: bool = True,
        dropout: float = 0.4,
    ) -> None:
        super().__init__()
        weights = R2Plus1D_18_Weights.KINETICS400_V1 if pretrained else None
        net = r2plus1d_18(weights=weights)
        in_features = net.fc.in_features
        net.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, num_classes),
        )
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Expects (B, C, T, H, W)
        if x.shape[1] != 3 and x.shape[2] == 3:
            x = x.permute(0, 2, 1, 3, 4)
        return self.net(x)


def build_model(
    arch: str,
    num_classes: int = 3,
    pretrained: bool = True,
    dropout: float = 0.4,
) -> nn.Module:
    """Instantiate a supported SCVD video classification architecture."""
    key = arch.lower()
    if key == "mobilenet_gru":
        return MobileNetV3BiGRU(
            num_classes=num_classes, pretrained=pretrained, dropout=dropout
        )
    if key == "r2plus1d_18":
        return R2Plus1DClassifier(
            num_classes=num_classes, pretrained=pretrained, dropout=dropout
        )
    raise ValueError(f"Unsupported architecture: {arch}")

