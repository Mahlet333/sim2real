"""
models/discriminator.py
───────────────────────
Domain discriminator for DANN.
Sits after the Gradient Reversal Layer (GRL) and predicts source vs target.
"""

import torch
import torch.nn as nn
from torch.autograd import Function


# ─── Gradient Reversal Layer ─────────────────────────────────────────────────

class GradientReversalFunction(Function):
    """
    Forward:  identity
    Backward: multiply gradient by -lambda_  (reversal)
    The lambda_ schedule follows Ganin et al. 2016:
        lambda_(p) = 2 / (1 + exp(-alpha * p)) - 1,  p in [0, 1]
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, lambda_: float) -> torch.Tensor:
        ctx.save_for_backward(torch.tensor(lambda_))
        return x.clone()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (lambda_,) = ctx.saved_tensors
        return -lambda_.item() * grad_output, None


class GradientReversalLayer(nn.Module):
    def __init__(self, alpha: float = 10.0):
        super().__init__()
        self.alpha = alpha
        self._p = 0.0          # training progress in [0, 1], updated externally

    @property
    def lambda_(self) -> float:
        """Smooth schedule from 0 → 1 as _p goes from 0 → 1."""
        import math
        return 2.0 / (1.0 + math.exp(-self.alpha * self._p)) - 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return GradientReversalFunction.apply(x, self.lambda_)

    def set_progress(self, p: float):
        self._p = float(p)


# ─── Discriminator ────────────────────────────────────────────────────────────

class DomainDiscriminator(nn.Module):
    """
    Binary MLP classifier: predicts P(source) given a feature vector.

    Architecture:  feature_dim → hidden* → 1
    The GRL is applied inside this module so the backbone receives
    reversed gradients automatically.

    Parameters
    ----------
    feature_dim  : matches FeatureExtractor.feature_dim
    hidden_dim   : width of intermediate layers
    n_layers     : total hidden layers (minimum 1)
    alpha        : GRL saturation coefficient
    """

    def __init__(self, feature_dim: int = 512, hidden_dim: int = 1024,
                 n_layers: int = 3, alpha: float = 10.0):
        super().__init__()
        self.grl = GradientReversalLayer(alpha=alpha)

        layers = []
        in_dim = feature_dim
        for _ in range(n_layers - 1):
            layers += [
                nn.Linear(in_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(0.5),
            ]
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, 1))   # binary logit

        self.net = nn.Sequential(*layers)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Returns domain logits (batch, 1).
        1 = source domain, 0 = target domain.
        """
        reversed_feat = self.grl(features)
        return self.net(reversed_feat)

    def set_progress(self, p: float):
        self.grl.set_progress(p)
