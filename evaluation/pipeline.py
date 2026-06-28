"""
evaluation/pipeline.py
──────────────────────
Automated multi-environment evaluation pipeline.

Runs a trained model against every shift level defined in config and
produces a structured results dictionary suitable for table + plot rendering.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data.synthetic_generator import (DOMAIN_SHIFT_LEVELS, SyntheticDataset,
                                      get_transform)
from evaluation.metrics import evaluate_model, compute_domain_gap


ENVIRONMENTS = list(DOMAIN_SHIFT_LEVELS.keys())   # source, easy, medium, hard


class MultiEnvironmentEvaluator:
    """
    Evaluates a backbone + classifier pair across all shift levels.

    Usage
    -----
    evaluator = MultiEnvironmentEvaluator(backbone, classifier, device)
    results   = evaluator.run(n_test=1000, image_size=224)
    evaluator.print_report(results)
    """

    def __init__(
        self,
        backbone:   nn.Module,
        classifier: nn.Module,
        device:     torch.device,
        n_classes:  int = 10,
        batch_size: int = 64,
    ):
        self.backbone   = backbone
        self.classifier = classifier
        self.device     = device
        self.n_classes  = n_classes
        self.batch_size = batch_size

    def _make_loader(self, domain: str, n_samples: int,
                     image_size: int, seed: int) -> DataLoader:
        ds = SyntheticDataset(
            n_samples=n_samples,
            image_size=image_size,
            shift_level=DOMAIN_SHIFT_LEVELS[domain],
            transform=get_transform("val", image_size),
            seed=seed + 200_000,   # test split offset
        )
        return DataLoader(ds, batch_size=self.batch_size, shuffle=False,
                          num_workers=0, pin_memory=False)

    def run(
        self,
        n_test:     int = 1000,
        image_size: int = 224,
        seed:       int = 42,
        environments: Optional[List[str]] = None,
    ) -> Dict[str, Dict]:
        """
        Returns
        -------
        {env_name: {accuracy, f1_macro, f1_weighted, domain_gap, ...}}
        """
        envs = environments or ENVIRONMENTS
        results: Dict[str, Dict] = {}

        print("\n── Multi-Environment Evaluation ──────────────────────────────")
        for env in envs:
            loader = self._make_loader(env, n_test, image_size, seed)
            m = evaluate_model(
                self.backbone, self.classifier, loader,
                self.device, self.n_classes,
            )
            results[env] = m
            print(f"  {env:<18}  acc={m['accuracy']:.3f}  "
                  f"f1={m['f1_macro']:.3f}")

        # annotate domain gap relative to source
        src_acc = results["source"]["accuracy"]
        for env, m in results.items():
            gap_info = compute_domain_gap(src_acc, m["accuracy"])
            results[env].update(gap_info)

        return results

    @staticmethod
    def print_report(results: Dict[str, Dict]):
        print("\n── Evaluation Report ─────────────────────────────────────────")
        header = f"{'Environment':<20} {'Accuracy':>9} {'F1 Macro':>9} {'Gap':>8}"
        print(header)
        print("─" * len(header))
        for env, m in results.items():
            print(f"{env:<20} {m['accuracy']:>8.1%} {m['f1_macro']:>8.1%} "
                  f"{m.get('domain_gap', 0):>7.1%}")
        print("─" * len(header))


# ─── Shift-level sweep ────────────────────────────────────────────────────────

def sweep_shift_levels(
    backbone:   nn.Module,
    classifier: nn.Module,
    device:     torch.device,
    shift_levels: List[float] = (0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0),
    n_test:     int = 500,
    image_size: int = 224,
    n_classes:  int = 10,
    batch_size: int = 64,
    seed:       int = 42,
) -> Dict[float, float]:
    """
    Sweep over continuous shift levels to produce a degradation curve.

    Returns {shift_level: target_accuracy}
    """
    backbone.eval()
    classifier.eval()
    results: Dict[float, float] = {}

    for shift in shift_levels:
        ds = SyntheticDataset(
            n_samples=n_test,
            image_size=image_size,
            shift_level=shift,
            transform=get_transform("val", image_size),
            seed=seed + 200_000,
        )
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                            num_workers=0)
        m = evaluate_model(backbone, classifier, loader, device, n_classes)
        results[shift] = m["accuracy"]
        print(f"  shift={shift:.2f}  acc={m['accuracy']:.3f}")

    return results
