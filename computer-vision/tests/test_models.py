"""Smoke tests for 3-class SCVD model architectures and forward shapes."""

from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models import build_model


def test_mobilenet_gru_forward_shape() -> None:
    model = build_model("mobilenet_gru", num_classes=3, pretrained=False)
    x = torch.randn(2, 3, 16, 224, 224)
    out = model(x)
    assert out.shape == (2, 3)


def test_r2plus1d_forward_shape() -> None:
    model = build_model("r2plus1d_18", num_classes=3, pretrained=False)
    x = torch.randn(2, 3, 16, 224, 224)
    out = model(x)
    assert out.shape == (2, 3)

