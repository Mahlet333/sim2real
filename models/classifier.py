"""
models/classifier.py
────────────────────
Task-specific classification head that sits on top of the feature extractor.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TaskClassifier(nn.Module):
    """
    2-layer MLP classifier head.

    Parameters
    ----------
    feature_dim : input dimension (matches FeatureExtractor.feature_dim)
    n_classes   : number of output classes
    hidden_dim  : hidden layer width
    dropout     : dropout rate
    """

    def __init__(self, feature_dim: int = 512, n_classes: int = 10,
                 hidden_dim: int = 256, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_classes),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Returns raw logits (batch, n_classes)."""
        return self.net(features)

    def predict_proba(self, features: torch.Tensor) -> torch.Tensor:
        return F.softmax(self.forward(features), dim=-1)


class DomainAdaptationModel(nn.Module):
    """
    Complete model: backbone + task classifier.
    Used by fine-tuning and MMD methods.
    DANN has its own wrapper that also holds the discriminator.
    """

    def __init__(self, backbone, classifier):
        super().__init__()
        self.backbone = backbone
        self.classifier = classifier

    def forward(self, x: torch.Tensor):
        features = self.backbone(x)
        logits   = self.classifier(features)
        return logits, features

    @torch.no_grad()
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)
