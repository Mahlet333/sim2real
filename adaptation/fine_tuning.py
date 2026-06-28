"""
adaptation/fine_tuning.py
─────────────────────────
Supervised fine-tuning baseline.

Two modes:
  1. HEAD-ONLY: freeze the backbone, only train the classifier head.
     Good when the target labeled set is very small (< 100 samples).
  2. FULL: fine-tune all parameters with a lower LR on the backbone.
     Better when ≥ 500 labeled target samples are available.

This is the strongest supervised upper bound and is also used as a warm-start
for the DANN + fine-tuning combination strategy.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.backbone import FeatureExtractor
from models.classifier import TaskClassifier
from utils.logger import ExperimentLogger


class FineTuningTrainer:
    """
    Parameters
    ----------
    backbone        : pre-trained feature extractor (from source training)
    classifier      : task head (from source training)
    device          : torch device
    freeze_backbone : if True, only train the classifier head (HEAD-ONLY mode)
    backbone_lr_scale: LR multiplier for backbone in FULL mode (e.g. 0.1)
    """

    def __init__(
        self,
        backbone:         FeatureExtractor,
        classifier:       TaskClassifier,
        device:           torch.device,
        freeze_backbone:  bool = True,
        backbone_lr_scale: float = 0.1,
        logger:           Optional[ExperimentLogger] = None,
    ):
        self.backbone         = backbone.to(device)
        self.classifier       = classifier.to(device)
        self.device           = device
        self.freeze_backbone  = freeze_backbone
        self.backbone_lr_scale = backbone_lr_scale
        self.logger           = logger

        self.criterion = nn.CrossEntropyLoss()

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad_(False)

    # ── optimizer ─────────────────────────────────────────────────────────────

    def build_optimizer(self, lr: float = 5e-5, weight_decay: float = 1e-4):
        if self.freeze_backbone:
            params = self.classifier.parameters()
        else:
            params = [
                {"params": self.backbone.parameters(),
                 "lr": lr * self.backbone_lr_scale},
                {"params": self.classifier.parameters(), "lr": lr},
            ]
        self.optimizer = torch.optim.Adam(params, lr=lr,
                                          weight_decay=weight_decay)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=50, eta_min=1e-7)

    # ── train step ────────────────────────────────────────────────────────────

    def _train_step(self, x: torch.Tensor,
                    y: torch.Tensor) -> Dict[str, float]:
        if self.freeze_backbone:
            self.backbone.eval()
        else:
            self.backbone.train()
        self.classifier.train()

        feats  = self.backbone(x)
        logits = self.classifier(feats)
        loss   = self.criterion(logits, y)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.classifier.parameters(), 1.0)
        if not self.freeze_backbone:
            nn.utils.clip_grad_norm_(self.backbone.parameters(), 1.0)
        self.optimizer.step()

        acc = (logits.argmax(1) == y).float().mean().item()
        return {"loss": loss.item(), "acc": acc}

    # ── epoch ─────────────────────────────────────────────────────────────────

    def train_epoch(self, loader: DataLoader) -> Dict[str, float]:
        totals: Dict[str, float] = {}
        n = 0
        for x, y in loader:
            x, y = x.to(self.device), y.to(self.device)
            m = self._train_step(x, y)
            for k, v in m.items():
                totals[k] = totals.get(k, 0.0) + v
            n += 1
        return {k: v / n for k, v in totals.items()}

    # ── validation ────────────────────────────────────────────────────────────

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> Dict[str, float]:
        self.backbone.eval()
        self.classifier.eval()
        correct = total = 0
        total_loss = 0.0
        for x, y in loader:
            x, y = x.to(self.device), y.to(self.device)
            logits = self.classifier(self.backbone(x))
            total_loss += self.criterion(logits, y).item()
            correct += (logits.argmax(1) == y).sum().item()
            total += y.size(0)
        return {"accuracy": correct / total,
                "loss": total_loss / len(loader)}

    # ── full run ──────────────────────────────────────────────────────────────

    def fit(
        self,
        target_train: DataLoader,
        source_val:   DataLoader,
        target_val:   DataLoader,
        epochs:       int = 20,
        lr:           float = 5e-5,
        weight_decay: float = 1e-4,
    ) -> Dict[str, list]:
        self.build_optimizer(lr, weight_decay)

        history: Dict[str, list] = {
            "train_acc": [], "val_source_acc": [],
            "val_target_acc": [], "train_loss": [],
        }
        best_acc = 0.0
        best_state = None

        mode = "HEAD-ONLY" if self.freeze_backbone else "FULL"
        pbar = tqdm(range(epochs), desc=f"Fine-tuning ({mode})")
        for epoch in pbar:
            train_m = self.train_epoch(target_train)
            val_src = self.evaluate(source_val)
            val_tgt = self.evaluate(target_val)
            self.scheduler.step()

            history["train_acc"].append(train_m["acc"])
            history["val_source_acc"].append(val_src["accuracy"])
            history["val_target_acc"].append(val_tgt["accuracy"])
            history["train_loss"].append(train_m["loss"])

            if val_tgt["accuracy"] > best_acc:
                best_acc = val_tgt["accuracy"]
                best_state = {
                    "backbone":   {k: v.cpu() for k, v in
                                   self.backbone.state_dict().items()},
                    "classifier": {k: v.cpu() for k, v in
                                   self.classifier.state_dict().items()},
                }

            pbar.set_postfix({
                "tgt_acc": f"{val_tgt['accuracy']:.3f}",
                "src_acc": f"{val_src['accuracy']:.3f}",
                "loss":    f"{train_m['loss']:.4f}",
            })

            if self.logger:
                self.logger.log_metrics(epoch, {
                    "train/acc":      train_m["acc"],
                    "train/loss":     train_m["loss"],
                    "val/source_acc": val_src["accuracy"],
                    "val/target_acc": val_tgt["accuracy"],
                })

        history["best_target_acc"] = best_acc
        history["best_state"] = best_state
        return history
