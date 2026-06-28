"""
adaptation/mmd.py
─────────────────
Maximum Mean Discrepancy (MMD) feature alignment.

MMD measures the distance between source and target feature distributions
in a reproducing kernel Hilbert space (RKHS) using a multi-scale RBF kernel.

Loss = L_cls(source) + λ_mmd · MMD²(f_source, f_target)

Reference: Gretton et al., "A Kernel Two-Sample Test", JMLR 2012.
           Long et al., "Learning Transferable Features with Deep Adaptation
           Networks", ICML 2015.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.backbone import FeatureExtractor
from models.classifier import TaskClassifier
from utils.logger import ExperimentLogger


# ─── MMD kernel ───────────────────────────────────────────────────────────────

def rbf_kernel(x: torch.Tensor, y: torch.Tensor, bandwidth: float) -> torch.Tensor:
    """
    Compute the RBF (Gaussian) kernel matrix between rows of x and y.
    K(x_i, y_j) = exp(-||x_i - y_j||² / (2 * bandwidth²))
    """
    # ||x_i - y_j||² via the identity ||a-b||² = ||a||²+||b||²-2<a,b>
    xx = (x * x).sum(dim=1, keepdim=True)         # (n, 1)
    yy = (y * y).sum(dim=1, keepdim=True)         # (m, 1)
    xy = x @ y.T                                  # (n, m)
    sq_dist = xx + yy.T - 2 * xy                  # (n, m)
    sq_dist = sq_dist.clamp(min=0.0)
    return torch.exp(-sq_dist / (2.0 * bandwidth ** 2))


def mmd_loss(
    source_features: torch.Tensor,
    target_features: torch.Tensor,
    bandwidths: List[float] = (0.1, 1.0, 10.0, 100.0),
) -> torch.Tensor:
    """
    Unbiased estimator of MMD² with multi-scale RBF kernel.

    MMD²(P, Q) = E[k(x,x')] - 2·E[k(x,y)] + E[k(y,y')]
                 where x,x' ~ P  and  y,y' ~ Q

    Parameters
    ----------
    source_features : (n, d)
    target_features : (m, d)
    bandwidths      : list of RBF bandwidth values (multi-scale)

    Returns
    -------
    Scalar MMD² value (non-negative).
    """
    n = source_features.size(0)
    m = target_features.size(0)

    total_mmd = torch.zeros(1, device=source_features.device)

    for bw in bandwidths:
        Kss = rbf_kernel(source_features, source_features, bw)
        Ktt = rbf_kernel(target_features, target_features, bw)
        Kst = rbf_kernel(source_features, target_features, bw)

        # unbiased: zero out diagonal of same-distribution terms
        Kss_sum = (Kss.sum() - Kss.trace()) / max(n * (n - 1), 1)
        Ktt_sum = (Ktt.sum() - Ktt.trace()) / max(m * (m - 1), 1)
        Kst_sum = Kst.mean()

        total_mmd = total_mmd + Kss_sum + Ktt_sum - 2.0 * Kst_sum

    return total_mmd / len(bandwidths)


# ─── MMD Trainer ──────────────────────────────────────────────────────────────

class MMDTrainer:
    """
    Trains the backbone + classifier to minimise:
        L_total = L_cls + λ_mmd · MMD²(feats_source, feats_target)

    Parameters
    ----------
    backbone      : shared ResNet feature extractor
    classifier    : task head
    device        : torch device
    lambda_mmd    : weight for MMD alignment loss
    bandwidths    : RBF kernel bandwidths
    """

    def __init__(
        self,
        backbone:   FeatureExtractor,
        classifier: TaskClassifier,
        device:     torch.device,
        lambda_mmd: float = 0.5,
        bandwidths: List[float] = (0.1, 1.0, 10.0, 100.0),
        logger:     Optional[ExperimentLogger] = None,
    ):
        self.backbone   = backbone.to(device)
        self.classifier = classifier.to(device)
        self.device     = device
        self.lambda_mmd = lambda_mmd
        self.bandwidths = list(bandwidths)
        self.logger     = logger

        self.task_criterion = nn.CrossEntropyLoss()

    # ── optimizer ─────────────────────────────────────────────────────────────

    def build_optimizer(self, lr: float = 1e-4, weight_decay: float = 1e-4):
        params = list(self.backbone.parameters()) + list(self.classifier.parameters())
        self.optimizer = torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=100, eta_min=1e-6)

    # ── single step ───────────────────────────────────────────────────────────

    def _train_step(
        self,
        x_source: torch.Tensor, y_source: torch.Tensor,
        x_target: torch.Tensor,
    ) -> Dict[str, float]:
        self.backbone.train()
        self.classifier.train()

        feats_s = self.backbone(x_source)
        feats_t = self.backbone(x_target)

        task_logits = self.classifier(feats_s)
        L_cls = self.task_criterion(task_logits, y_source)
        L_mmd = mmd_loss(feats_s, feats_t, self.bandwidths)
        L_total = L_cls + self.lambda_mmd * L_mmd

        self.optimizer.zero_grad()
        L_total.backward()
        nn.utils.clip_grad_norm_(
            list(self.backbone.parameters()) + list(self.classifier.parameters()), 1.0)
        self.optimizer.step()

        preds = task_logits.argmax(dim=1)
        task_acc = (preds == y_source).float().mean().item()

        return {
            "loss_task":  L_cls.item(),
            "loss_mmd":   L_mmd.item(),
            "loss_total": L_total.item(),
            "task_acc":   task_acc,
        }

    # ── epoch ─────────────────────────────────────────────────────────────────

    def train_epoch(
        self,
        source_loader: DataLoader,
        target_loader: DataLoader,
    ) -> Dict[str, float]:
        target_iter = iter(target_loader)
        totals: Dict[str, float] = {}
        n_steps = 0

        for x_s, y_s in source_loader:
            try:
                x_t, _ = next(target_iter)
            except StopIteration:
                target_iter = iter(target_loader)
                x_t, _ = next(target_iter)

            x_s, y_s = x_s.to(self.device), y_s.to(self.device)
            x_t = x_t.to(self.device)

            metrics = self._train_step(x_s, y_s, x_t)
            for k, v in metrics.items():
                totals[k] = totals.get(k, 0.0) + v
            n_steps += 1

        return {k: v / n_steps for k, v in totals.items()}

    # ── validation ────────────────────────────────────────────────────────────

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> Dict[str, float]:
        self.backbone.eval()
        self.classifier.eval()
        correct = total = 0
        total_loss = 0.0

        for x, y in loader:
            x, y = x.to(self.device), y.to(self.device)
            feats = self.backbone(x)
            logits = self.classifier(feats)
            total_loss += self.task_criterion(logits, y).item()
            correct += (logits.argmax(1) == y).sum().item()
            total += y.size(0)

        return {"accuracy": correct / total, "loss": total_loss / len(loader)}

    # ── full run ──────────────────────────────────────────────────────────────

    def fit(
        self,
        source_train: DataLoader,
        source_val:   DataLoader,
        target_train: DataLoader,
        target_val:   DataLoader,
        epochs:       int = 50,
        lr:           float = 1e-4,
        weight_decay: float = 1e-4,
    ) -> Dict[str, list]:
        self.build_optimizer(lr, weight_decay)

        history: Dict[str, list] = {
            "train_task_acc": [], "val_source_acc": [],
            "val_target_acc": [], "loss_task": [], "loss_mmd": [],
        }
        best_target_acc = 0.0
        best_state = None

        pbar = tqdm(range(epochs), desc="MMD Training")
        for epoch in pbar:
            train_m = self.train_epoch(source_train, target_train)
            val_src = self.evaluate(source_val)
            val_tgt = self.evaluate(target_val)
            self.scheduler.step()

            history["train_task_acc"].append(train_m["task_acc"])
            history["val_source_acc"].append(val_src["accuracy"])
            history["val_target_acc"].append(val_tgt["accuracy"])
            history["loss_task"].append(train_m["loss_task"])
            history["loss_mmd"].append(train_m["loss_mmd"])

            if val_tgt["accuracy"] > best_target_acc:
                best_target_acc = val_tgt["accuracy"]
                best_state = {
                    "backbone":   {k: v.cpu() for k, v in self.backbone.state_dict().items()},
                    "classifier": {k: v.cpu() for k, v in self.classifier.state_dict().items()},
                }

            pbar.set_postfix({
                "src":   f"{val_src['accuracy']:.3f}",
                "tgt":   f"{val_tgt['accuracy']:.3f}",
                "MMD":   f"{train_m['loss_mmd']:.4f}",
            })

            if self.logger:
                self.logger.log_metrics(epoch, {
                    **{f"train/{k}": v for k, v in train_m.items()},
                    "val/source_acc": val_src["accuracy"],
                    "val/target_acc": val_tgt["accuracy"],
                })

        history["best_target_acc"] = best_target_acc
        history["best_state"] = best_state
        return history
