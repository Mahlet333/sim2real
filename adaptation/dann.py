"""
adaptation/dann.py
──────────────────
Domain-Adversarial Neural Network (DANN) trainer.

Reference: Ganin et al., "Domain-Adversarial Training of Neural Networks"
           JMLR 2016.  https://arxiv.org/abs/1505.07818

Training loop:
  For each mini-batch:
    1. Sample (x_s, y_s) from source,  x_t from target (unlabelled).
    2. Extract features:  f_s = backbone(x_s),  f_t = backbone(x_t)
    3. Task loss:         L_cls = CE(classifier(f_s), y_s)
    4. Domain loss:       L_dom = BCE(discriminator(GRL(f_s)), 1)
                                + BCE(discriminator(GRL(f_t)), 0)
    5. Total loss:        L = L_cls + λ · L_dom
    6. Back-prop with the GRL automatically reversing discriminator gradients.
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.backbone import FeatureExtractor
from models.classifier import TaskClassifier
from models.discriminator import DomainDiscriminator
from utils.logger import ExperimentLogger


class DANNTrainer:
    """
    Parameters
    ----------
    backbone       : shared feature extractor
    classifier     : task head
    discriminator  : domain head (contains GRL internally)
    device         : torch device
    lambda_domain  : domain loss weight λ
    """

    def __init__(
        self,
        backbone:      FeatureExtractor,
        classifier:    TaskClassifier,
        discriminator: DomainDiscriminator,
        device:        torch.device,
        lambda_domain: float = 1.0,
        logger:        Optional[ExperimentLogger] = None,
    ):
        self.backbone      = backbone.to(device)
        self.classifier    = classifier.to(device)
        self.discriminator = discriminator.to(device)
        self.device        = device
        self.lambda_domain = lambda_domain
        self.logger        = logger

        self.task_criterion   = nn.CrossEntropyLoss()
        self.domain_criterion = nn.BCEWithLogitsLoss()

    # ── optimizer factory ─────────────────────────────────────────────────────

    def build_optimizers(self, lr: float = 1e-4, weight_decay: float = 1e-4,
                         discriminator_lr: float = 1e-4):
        self.opt_backbone = torch.optim.Adam(
            self.backbone.parameters(), lr=lr, weight_decay=weight_decay)
        self.opt_classifier = torch.optim.Adam(
            self.classifier.parameters(), lr=lr, weight_decay=weight_decay)
        self.opt_discriminator = torch.optim.Adam(
            self.discriminator.parameters(),
            lr=discriminator_lr, weight_decay=weight_decay)

    def build_schedulers(self, total_steps: int):
        def cosine_fn(step):
            return 0.5 * (1 + math.cos(math.pi * step / total_steps))

        self.sched_backbone    = torch.optim.lr_scheduler.LambdaLR(
            self.opt_backbone,    cosine_fn)
        self.sched_classifier  = torch.optim.lr_scheduler.LambdaLR(
            self.opt_classifier,  cosine_fn)
        self.sched_discriminator = torch.optim.lr_scheduler.LambdaLR(
            self.opt_discriminator, cosine_fn)

    def _step_schedulers(self):
        for sched in (self.sched_backbone, self.sched_classifier,
                      self.sched_discriminator):
            sched.step()

    # ── single training step ──────────────────────────────────────────────────

    def _train_step(
        self,
        x_source: torch.Tensor, y_source: torch.Tensor,
        x_target: torch.Tensor,
        progress: float,                  # in [0, 1]
    ) -> Dict[str, float]:
        self.backbone.train()
        self.classifier.train()
        self.discriminator.train()

        # update GRL schedule
        self.discriminator.set_progress(progress)

        # domain labels
        bs = x_source.size(0)
        bt = x_target.size(0)
        dom_source = torch.ones(bs,  1, device=self.device)
        dom_target = torch.zeros(bt, 1, device=self.device)

        # ── forward ──────────────────────────────────────────────────────────
        feats_s = self.backbone(x_source)
        feats_t = self.backbone(x_target)

        task_logits   = self.classifier(feats_s)
        dom_logits_s  = self.discriminator(feats_s)
        dom_logits_t  = self.discriminator(feats_t)

        # ── losses ───────────────────────────────────────────────────────────
        L_cls = self.task_criterion(task_logits, y_source)
        L_dom = (self.domain_criterion(dom_logits_s, dom_source)
               + self.domain_criterion(dom_logits_t, dom_target)) * 0.5
        L_total = L_cls + self.lambda_domain * L_dom

        # ── backward ─────────────────────────────────────────────────────────
        for opt in (self.opt_backbone, self.opt_classifier, self.opt_discriminator):
            opt.zero_grad()

        L_total.backward()

        nn.utils.clip_grad_norm_(self.backbone.parameters(),    1.0)
        nn.utils.clip_grad_norm_(self.classifier.parameters(),  1.0)
        nn.utils.clip_grad_norm_(self.discriminator.parameters(), 1.0)

        for opt in (self.opt_backbone, self.opt_classifier, self.opt_discriminator):
            opt.step()

        # domain accuracy (for monitoring, not used in loss)
        with torch.no_grad():
            dom_preds = torch.cat([dom_logits_s, dom_logits_t]).sigmoid() > 0.5
            dom_labels = torch.cat([dom_source, dom_target]).bool()
            dom_acc = (dom_preds == dom_labels).float().mean().item()

        preds = task_logits.argmax(dim=1)
        task_acc = (preds == y_source).float().mean().item()

        return {
            "loss_task":    L_cls.item(),
            "loss_domain":  L_dom.item(),
            "loss_total":   L_total.item(),
            "task_acc":     task_acc,
            "domain_acc":   dom_acc,
            "grl_lambda":   self.discriminator.grl.lambda_,
        }

    # ── epoch loop ────────────────────────────────────────────────────────────

    def train_epoch(
        self,
        source_loader: DataLoader,
        target_loader: DataLoader,
        epoch: int,
        total_epochs: int,
    ) -> Dict[str, float]:
        """
        Runs one epoch over the shorter of source/target loaders.
        Returns averaged metrics.
        """
        target_iter = iter(target_loader)
        totals: Dict[str, float] = {}
        n_steps = 0

        for step, (x_s, y_s) in enumerate(source_loader):
            # cycle target loader
            try:
                x_t, _ = next(target_iter)
            except StopIteration:
                target_iter = iter(target_loader)
                x_t, _ = next(target_iter)

            x_s, y_s = x_s.to(self.device), y_s.to(self.device)
            x_t = x_t.to(self.device)

            # global progress for GRL schedule
            global_step = epoch * len(source_loader) + step
            total_steps = total_epochs * len(source_loader)
            progress = global_step / max(total_steps, 1)

            metrics = self._train_step(x_s, y_s, x_t, progress)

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
            loss = self.task_criterion(logits, y)
            preds = logits.argmax(dim=1)
            correct += (preds == y).sum().item()
            total   += y.size(0)
            total_loss += loss.item()

        n = len(loader)
        return {
            "accuracy": correct / total,
            "loss":     total_loss / n,
        }

    # ── full training run ─────────────────────────────────────────────────────

    def fit(
        self,
        source_train: DataLoader,
        source_val:   DataLoader,
        target_train: DataLoader,
        target_val:   DataLoader,
        epochs:       int = 50,
        lr:           float = 1e-4,
        weight_decay: float = 1e-4,
        discriminator_lr: float = 1e-4,
    ) -> Dict[str, list]:
        total_steps = epochs * len(source_train)
        self.build_optimizers(lr, weight_decay, discriminator_lr)
        self.build_schedulers(total_steps)

        history: Dict[str, list] = {
            "train_task_acc": [], "train_domain_acc": [],
            "val_source_acc": [], "val_target_acc": [],
            "loss_task": [], "loss_domain": [], "grl_lambda": [],
        }
        best_target_acc = 0.0
        best_state = None

        pbar = tqdm(range(epochs), desc="DANN Training")
        for epoch in pbar:
            train_m = self.train_epoch(
                source_train, target_train, epoch, epochs)
            val_src = self.evaluate(source_val)
            val_tgt = self.evaluate(target_val)

            self._step_schedulers()

            history["train_task_acc"].append(train_m["task_acc"])
            history["train_domain_acc"].append(train_m["domain_acc"])
            history["val_source_acc"].append(val_src["accuracy"])
            history["val_target_acc"].append(val_tgt["accuracy"])
            history["loss_task"].append(train_m["loss_task"])
            history["loss_domain"].append(train_m["loss_domain"])
            history["grl_lambda"].append(train_m["grl_lambda"])

            if val_tgt["accuracy"] > best_target_acc:
                best_target_acc = val_tgt["accuracy"]
                best_state = {
                    "backbone":      {k: v.cpu() for k, v in
                                      self.backbone.state_dict().items()},
                    "classifier":    {k: v.cpu() for k, v in
                                      self.classifier.state_dict().items()},
                    "discriminator": {k: v.cpu() for k, v in
                                      self.discriminator.state_dict().items()},
                }

            pbar.set_postfix({
                "src_acc":  f"{val_src['accuracy']:.3f}",
                "tgt_acc":  f"{val_tgt['accuracy']:.3f}",
                "L_cls":    f"{train_m['loss_task']:.3f}",
                "L_dom":    f"{train_m['loss_domain']:.3f}",
                "λ_grl":    f"{train_m['grl_lambda']:.3f}",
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
