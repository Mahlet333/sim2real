"""
utils/checkpoint.py
───────────────────
Model checkpoint save / load helpers.

Saves everything needed to resume training or run inference:
  - backbone state_dict
  - classifier state_dict
  - discriminator state_dict (optional, for DANN)
  - training metadata (epoch, metrics, config)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn


def save_checkpoint(
    path:          str,
    backbone:      nn.Module,
    classifier:    nn.Module,
    discriminator: Optional[nn.Module] = None,
    epoch:         int = 0,
    metrics:       Optional[Dict[str, float]] = None,
    config:        Optional[Dict] = None,
):
    """Save a full training checkpoint to disk."""
    ckpt: Dict[str, Any] = {
        "epoch":     epoch,
        "metrics":   metrics or {},
        "config":    config or {},
        "backbone":  backbone.state_dict(),
        "classifier": classifier.state_dict(),
    }
    if discriminator is not None:
        ckpt["discriminator"] = discriminator.state_dict()

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, path)
    print(f"  ✓ Checkpoint saved → {path}")


def load_checkpoint(
    path:          str,
    backbone:      nn.Module,
    classifier:    nn.Module,
    discriminator: Optional[nn.Module] = None,
    device:        Optional[torch.device] = None,
    strict:        bool = True,
) -> Dict[str, Any]:
    """
    Load a checkpoint into the provided model objects (in-place).

    Returns
    -------
    The metadata dict (epoch, metrics, config).
    """
    map_location = device or torch.device("cpu")
    ckpt = torch.load(path, map_location=map_location)

    backbone.load_state_dict(ckpt["backbone"], strict=strict)
    classifier.load_state_dict(ckpt["classifier"], strict=strict)

    if discriminator is not None and "discriminator" in ckpt:
        discriminator.load_state_dict(ckpt["discriminator"], strict=strict)

    print(f"  ✓ Checkpoint loaded ← {path}  "
          f"(epoch={ckpt.get('epoch', '?')})")

    return {k: v for k, v in ckpt.items()
            if k not in ("backbone", "classifier", "discriminator")}


def load_best_state(
    best_state:    Dict[str, Dict],
    backbone:      nn.Module,
    classifier:    nn.Module,
    discriminator: Optional[nn.Module] = None,
    device:        Optional[torch.device] = None,
):
    """
    Load from an in-memory best_state dict (as stored in trainer history).
    Used to restore the best model at the end of a training run without
    writing to disk.
    """
    map_location = device or torch.device("cpu")

    def _load(module, key):
        if key in best_state and module is not None:
            state = {k: v.to(map_location) for k, v in best_state[key].items()}
            module.load_state_dict(state)

    _load(backbone,      "backbone")
    _load(classifier,    "classifier")
    _load(discriminator, "discriminator")
