"""
evaluate.py
───────────
Standalone evaluation script. Loads a saved checkpoint and runs:
  - Multi-environment accuracy sweep
  - t-SNE feature visualisation (before/after adaptation)
  - Confusion matrix on target test set
  - Shift-level degradation curve
  - Full classification report

Usage
-----
python evaluate.py --checkpoint outputs/dann_target_hard_*/best.pt --visualize
python evaluate.py --checkpoint outputs/baseline_*/best.pt --target-domain target_medium
"""

import argparse
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data.synthetic_generator import make_dataset, get_transform, DOMAIN_SHIFT_LEVELS
from models.backbone import FeatureExtractor
from models.classifier import TaskClassifier
from models.discriminator import DomainDiscriminator
from evaluation.metrics import (evaluate_model, compute_domain_gap,
                                 full_classification_report, get_confusion_matrix)
from evaluation.pipeline import MultiEnvironmentEvaluator, sweep_shift_levels
from evaluation.visualizer import (plot_tsne, plot_confusion_matrix,
                                    plot_shift_degradation, extract_features_for_tsne)
from utils.checkpoint import load_checkpoint
from torch.utils.data import DataLoader


def load_config(path: str):
    with open(path) as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="Evaluate a saved sim-to-real checkpoint")
    parser.add_argument("--checkpoint",    required=True,
                        help="Path to .pt checkpoint file")
    parser.add_argument("--config",        default="configs/config.yaml")
    parser.add_argument("--target-domain", default="target_hard",
                        choices=list(DOMAIN_SHIFT_LEVELS.keys()))
    parser.add_argument("--n-test",        type=int, default=1000)
    parser.add_argument("--visualize",     action="store_true",
                        help="Generate all visualisation plots")
    parser.add_argument("--output-dir",    default=None,
                        help="Directory for plots (defaults to checkpoint dir)")
    args = parser.parse_args()

    cfg    = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Device    : {device}")
    print(f"  Checkpoint: {args.checkpoint}")

    out_dir = Path(args.output_dir or Path(args.checkpoint).parent / "eval_plots")
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── build models ──────────────────────────────────────────────────────────
    mc = cfg["model"]; dc = cfg["dann"]
    backbone = FeatureExtractor(
        backbone=mc["backbone"], pretrained=False,
        feature_dim=mc["feature_dim"], dropout=mc["dropout"])
    classifier = TaskClassifier(
        feature_dim=mc["feature_dim"], n_classes=cfg["data"]["n_classes"],
        hidden_dim=mc["hidden_dim"], dropout=mc["dropout"])
    discriminator = DomainDiscriminator(
        feature_dim=mc["feature_dim"], hidden_dim=dc["discriminator_hidden"],
        n_layers=dc["n_discriminator_layers"], alpha=dc["grl_alpha"])

    meta = load_checkpoint(
        args.checkpoint, backbone, classifier, discriminator, device=device)
    backbone.to(device); classifier.to(device); discriminator.to(device)

    method = meta.get("config", {}).get("method", "unknown")
    print(f"  Method    : {method}")

    # ── data loaders ──────────────────────────────────────────────────────────
    bsz  = cfg["training"]["batch_size"]
    seed = cfg["training"]["seed"]
    kw   = dict(batch_size=bsz, shuffle=False, num_workers=0)

    src_loader = DataLoader(
        make_dataset("source", "val", args.n_test, cfg["data"]["image_size"], seed),
        **kw)
    tgt_loader = DataLoader(
        make_dataset(args.target_domain, "val", args.n_test,
                     cfg["data"]["image_size"], seed),
        **kw)

    # ── core metrics ──────────────────────────────────────────────────────────
    print("\n── Core Metrics ──────────────────────────────────────────────")
    src_m = evaluate_model(backbone, classifier, src_loader, device,
                            cfg["data"]["n_classes"])
    tgt_m = evaluate_model(backbone, classifier, tgt_loader, device,
                            cfg["data"]["n_classes"])
    gap   = compute_domain_gap(src_m["accuracy"], tgt_m["accuracy"])

    print(f"  Source accuracy : {src_m['accuracy']:.4f}")
    print(f"  Target accuracy : {tgt_m['accuracy']:.4f}")
    print(f"  Domain gap      : {gap['domain_gap']:.4f}")
    print(f"  Relative gap    : {gap['relative_gap_pct']:.1f}%")
    print(f"  Target F1 macro : {tgt_m['f1_macro']:.4f}")

    # ── classification report ─────────────────────────────────────────────────
    from data.synthetic_generator import SHAPE_CLASSES
    print("\n── Classification Report (Target) ────────────────────────────")
    print(full_classification_report(
        tgt_m["y_true"], tgt_m["y_pred"], SHAPE_CLASSES))

    # ── multi-environment sweep ───────────────────────────────────────────────
    print("\n── Multi-Environment Evaluation ──────────────────────────────")
    evaluator = MultiEnvironmentEvaluator(backbone, classifier, device,
                                           n_classes=cfg["data"]["n_classes"],
                                           batch_size=bsz)
    env_results = evaluator.run(n_test=args.n_test,
                                 image_size=cfg["data"]["image_size"],
                                 seed=seed)
    MultiEnvironmentEvaluator.print_report(env_results)

    # ── visualisations ────────────────────────────────────────────────────────
    if args.visualize:
        print("\n── Generating plots …")

        # Confusion matrix
        from evaluation.metrics import get_confusion_matrix
        cm = get_confusion_matrix(tgt_m["y_true"], tgt_m["y_pred"])
        plot_confusion_matrix(
            cm, class_names=SHAPE_CLASSES,
            title=f"Confusion Matrix — {method} (target)",
            save_path=str(out_dir / "confusion_matrix.png"),
        )

        # t-SNE
        src_feats, src_lbl, tgt_feats, tgt_lbl = extract_features_for_tsne(
            backbone, src_loader, tgt_loader, device, max_samples=800)
        plot_tsne(
            src_feats, tgt_feats, src_lbl, tgt_lbl,
            title=f"Feature Embedding — {method}",
            save_path=str(out_dir / "tsne.png"),
        )

        # Shift degradation curve
        print("\n  Running shift sweep …")
        sweep_levels = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
        curve = sweep_shift_levels(
            backbone, classifier, device,
            shift_levels=sweep_levels,
            n_test=300, image_size=cfg["data"]["image_size"],
            n_classes=cfg["data"]["n_classes"],
            batch_size=bsz, seed=seed,
        )
        plot_shift_degradation(
            {method: curve},
            save_path=str(out_dir / "shift_degradation.png"),
        )

        print(f"\n  All plots saved → {out_dir}")

    print(f"\n✓ Evaluation complete.")


if __name__ == "__main__":
    main()
