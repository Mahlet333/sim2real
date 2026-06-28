"""
models/backbone.py
──────────────────
Shared ResNet feature extractor used by all adaptation methods.
The forward pass returns a flat feature vector (batch, feature_dim).
"""

import torch
import torch.nn as nn
from torchvision import models


class FeatureExtractor(nn.Module):
    """
    ResNet-50 (or ResNet-18 for quick experiments) with the classification
    head replaced by an adaptive average-pool + optional projection MLP.

    Parameters
    ----------
    backbone    : "resnet50" | "resnet18" | "resnet34"
    pretrained  : use ImageNet weights
    feature_dim : output embedding dimension
    dropout     : dropout rate in projection MLP
    """

    _BACKBONE_CHANNELS = {
        "resnet18": 512,
        "resnet34": 512,
        "resnet50": 2048,
    }

    def __init__(self, backbone: str = "resnet50", pretrained: bool = True,
                 feature_dim: int = 512, dropout: float = 0.3):
        super().__init__()
        assert backbone in self._BACKBONE_CHANNELS, \
            f"backbone must be one of {list(self._BACKBONE_CHANNELS)}"

        weights = "IMAGENET1K_V1" if pretrained else None
        base = getattr(models, backbone)(weights=weights)
        in_ch = self._BACKBONE_CHANNELS[backbone]

        # strip the classification head
        self.conv_layers = nn.Sequential(*list(base.children())[:-1])
        self.pool = nn.AdaptiveAvgPool2d(1)

        # projection MLP: in_ch → hidden → feature_dim
        hidden = max(in_ch // 2, feature_dim)
        self.projector = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_ch, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, feature_dim),
            nn.BatchNorm1d(feature_dim),
            nn.ReLU(inplace=True),
        )

        self.feature_dim = feature_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_layers(x)
        x = self.pool(x)
        x = self.projector(x)
        return x  # (batch, feature_dim)
