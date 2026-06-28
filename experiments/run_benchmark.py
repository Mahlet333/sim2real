"""
experiments/run_benchmark.py
─────────────────────────────
Automated ablation benchmark runner.

Trains every method (baseline → fine_tuning → mmd → dann → dann_mmd)
across multiple seeds and shift levels, then generates a full suite of
evaluation plots and a markdown summary table.

Usage
-----
# Full benchmark (all methods, 3 seeds, all shift levels)
python experiments/run_benchmark.py --config configs/config.yaml

# Quick smoke test (1 seed, 5 epochs, small data)
python experiments/run_benchmark.py --config configs/config.yaml --quick

# Only specific methods
python experiments/run_benchmark.py --methods baseline dann --n-seeds 1
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import random
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import yaml

# ── make sure project root is on path ─────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.synthetic_generator import make_dataset, DOMAIN_SHIFT_LEVELS
from models.backbone import FeatureExtractor
from models.classifier import TaskClassifier
from models.discriminator import DomainDiscriminator
from adaptation.dann import DANNTrainer
from adaptation.mmd import MMDTrainer
from adaptation.fine_tuning import FineTuningTrainer
from evaluation.metrics import (evaluate_model, compute_domain_gap,
                                 compute_gap_closed, format_benchmark_table)
from evaluation.pipeline import MultiEnvironmentEvaluator, sweep_shift_levels
from evaluation.visualizer import (plot_benchmark_bars, plot_gap_closed,
                                    plot_shift_degradation, plot_training_curves,
                                    plot_tsne, extract_features_for_tsne)
from utils.logger import ExperimentLogger
from utils.checkpoint import save_checkpoint, load_best_state
from torch.utils.data import DataLoader


# ─── helpers ──────────────────────────────────────────────────────────────────

def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_config(path: str) -> Dict:
    with open(path) as f:
        return yaml.safe_load(f)


def build_loaders(cfg, target_domain="target_hard", seed=42):
    dc = cfg["data"]; bsz = cfg["training"]["batch_size"]
    kw = dict(num_workers=0, pin_memory=False)
    return (
        DataLoader(make_dataset("source",        "train", dc["n_synthetic_train"], dc["image_size"], seed),
                   batch_size=bsz, shuffle=True,  **kw),
        DataLoader(make_dataset("source",        "val",   dc["n_synthetic_val"],   dc["image_size"], seed),
                   batch_size=bsz, shuffle=False, **kw),
        DataLoader(make_dataset(target_domain,   "train", dc["n_synthetic_train"], dc["image_size"], seed),
                   batch_size=bsz, shuffle=True,  **kw),
        DataLoader(make_dataset(target_domain,   "val",   dc["n_synthetic_val"],   dc["image_size"], seed),
                   batch_size=bsz, shuffle=False, **kw),
        DataLoader(make_dataset(target_domain,   "train", dc["n_real_train"],      dc["image_size"], seed+1),
                   batch_size=bsz, shuffle=True,  **kw),
    )


def build_fresh_models(cfg, device):
    mc = cfg["model"]; dc = cfg["dann"]
    backbone = FeatureExtractor(
        backbone=mc["backbone"], pretrained=mc["pretrained"],
        feature_dim=mc["feature_dim"], dropout=mc["dropout"]).to(device)
    classifier = TaskClassifier(
        feature_dim=mc["feature_dim"], n_classes=cfg["data"]["n_classes"],
        hidden_dim=mc["hidden_dim"], dropout=mc["dropout"]).to(device)
    discriminator = DomainDiscriminator(
        feature_dim=mc["feature_dim"], hidden_dim=dc["discriminator_hidden"],
        n_layers=dc["n_discriminator_layers"], alpha=dc["grl_alpha"]).to(device)
    return backbone, classifier, discriminator


# ─── Individual method runners ────────────────────────────────────────────────

def run_baseline(backbone, classifier, src_train, src_val, cfg, device):
    from tqdm import tqdm
    import torch.nn as nn
    tc = cfg["training"]
    criterion = nn.CrossEntropyLoss()
    params = list(backbone.parameters()) + list(classifier.parameters())
    opt   = torch.optim.Adam(params, lr=tc["learning_rate"], weight_decay=tc["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tc["epochs"], eta_min=1e-6)

    best_acc = 0.0; best_state = None; history = {"val_source_acc": [], "loss": []}
    for epoch in tqdm(range(tc["epochs"]), desc="Baseline", leave=False):
        backbone.train(); classifier.train()
        ep_loss = 0; n = 0
        for x, y in src_train:
            x, y = x.to(device), y.to(device)
            loss = criterion(classifier(backbone(x)), y)
            opt.zero_grad(); loss.backward(); opt.step()
            ep_loss += loss.item(); n += 1
        sched.step()
        val_m = evaluate_model(backbone, classifier, src_val, device, cfg["data"]["n_classes"])
        history["val_source_acc"].append(val_m["accuracy"])
        history["loss"].append(ep_loss / n)
        if val_m["accuracy"] > best_acc:
            best_acc = val_m["accuracy"]
            best_state = {"backbone": {k: v.cpu() for k, v in backbone.state_dict().items()},
                          "classifier": {k: v.cpu() for k, v in classifier.state_dict().items()}}
    history.update({"best_source_acc": best_acc, "best_state": best_state})
    return history


def run_fine_tuning(backbone, classifier, src_train, src_val,
                    tgt_labeled, tgt_val, cfg, device):
    # pre-train on source
    pre = run_baseline(backbone, classifier, src_train, src_val, cfg, device)
    load_best_state(pre["best_state"], backbone, classifier)

    ft_cfg = cfg["fine_tuning"]
    trainer = FineTuningTrainer(backbone, classifier, device,
                                freeze_backbone=ft_cfg["freeze_backbone"])
    return trainer.fit(tgt_labeled, src_val, tgt_val,
                       epochs=ft_cfg["epochs"], lr=ft_cfg["learning_rate"])


def run_mmd(backbone, classifier, src_train, src_val,
            tgt_train, tgt_val, cfg, device):
    mc = cfg["mmd"]; tc = cfg["training"]
    trainer = MMDTrainer(backbone, classifier, device,
                         lambda_mmd=mc["lambda_mmd"],
                         bandwidths=mc["kernel_bandwidths"])
    return trainer.fit(src_train, src_val, tgt_train, tgt_val,
                       epochs=tc["epochs"], lr=tc["learning_rate"],
                       weight_decay=tc["weight_decay"])


def run_dann(backbone, classifier, discriminator, src_train, src_val,
             tgt_train, tgt_val, cfg, device):
    dc = cfg["dann"]; tc = cfg["training"]
    trainer = DANNTrainer(backbone, classifier, discriminator, device,
                          lambda_domain=dc["lambda_domain"])
    return trainer.fit(src_train, src_val, tgt_train, tgt_val,
                       epochs=tc["epochs"], lr=tc["learning_rate"],
                       weight_decay=tc["weight_decay"],
                       discriminator_lr=dc["discriminator_lr"])


def run_dann_mmd(backbone, classifier, discriminator, src_train, src_val,
                 tgt_train, tgt_val, cfg, device):
    """Thin wrapper: re-uses the combined trainer from train.py."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from train import train_dann_mmd
    from utils.logger import ExperimentLogger
    logger = ExperimentLogger("dann_mmd_inner", output_dir="/tmp/dann_mmd_inner")
    return train_dann_mmd(backbone, classifier, discriminator,
                           src_train, src_val, tgt_train, tgt_val,
                           cfg, device, logger)


# ─── Single method evaluation wrapper ────────────────────────────────────────

def evaluate_method(
    method:        str,
    cfg:           Dict,
    device:        torch.device,
    target_domain: str = "target_hard",
    seed:          int = 42,
) -> Dict:
    set_seed(seed)
    backbone, classifier, discriminator = build_fresh_models(cfg, device)
    src_train, src_val, tgt_train, tgt_val, tgt_labeled = build_loaders(
        cfg, target_domain, seed)

    print(f"\n  ── {method.upper()} (seed={seed}) ──")
    t0 = time.time()

    if method == "baseline":
        history = run_baseline(backbone, classifier, src_train, src_val, cfg, device)
        load_best_state(history["best_state"], backbone, classifier)

    elif method == "fine_tuning":
        history = run_fine_tuning(backbone, classifier, src_train, src_val,
                                  tgt_labeled, tgt_val, cfg, device)
        load_best_state(history["best_state"], backbone, classifier)

    elif method == "mmd":
        history = run_mmd(backbone, classifier, src_train, src_val,
                          tgt_train, tgt_val, cfg, device)
        load_best_state(history["best_state"], backbone, classifier)

    elif method == "dann":
        history = run_dann(backbone, classifier, discriminator,
                           src_train, src_val, tgt_train, tgt_val, cfg, device)
        load_best_state(history["best_state"], backbone, classifier, discriminator)

    elif method == "dann_mmd":
        history = run_dann_mmd(backbone, classifier, discriminator,
                                src_train, src_val, tgt_train, tgt_val, cfg, device)
        load_best_state(history["best_state"], backbone, classifier, discriminator)
    else:
        raise ValueError(f"Unknown method: {method}")

    elapsed = time.time() - t0

    # evaluate
    src_m = evaluate_model(backbone, classifier, src_val, device,
                           cfg["data"]["n_classes"])
    tgt_m = evaluate_model(backbone, classifier, tgt_val, device,
                           cfg["data"]["n_classes"])
    gap   = compute_domain_gap(src_m["accuracy"], tgt_m["accuracy"])

    result = {
        "source_acc":  src_m["accuracy"],
        "target_acc":  tgt_m["accuracy"],
        "f1_macro":    tgt_m["f1_macro"],
        "f1_weighted": tgt_m["f1_weighted"],
        "domain_gap":  gap["domain_gap"],
        "elapsed_s":   elapsed,
        "history":     {k: v for k, v in history.items()
                        if isinstance(v, list)},
        "backbone":    backbone,
        "classifier":  classifier,
        "discriminator": discriminator,
    }
    return result


# ─── Main benchmark loop ──────────────────────────────────────────────────────

def run_benchmark(
    cfg:           Dict,
    methods:       List[str],
    n_seeds:       int = 3,
    target_domain: str = "target_hard",
    output_dir:    str = "outputs/benchmark",
    device:        Optional[torch.device] = None,
    shift_sweep:   bool = True,
    generate_tsne: bool = True,
):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    seeds = [cfg["training"]["seed"] + i for i in range(n_seeds)]

    # ── per-seed results ──────────────────────────────────────────────────────
    all_results: Dict[str, List[Dict]] = {m: [] for m in methods}

    for method in methods:
        for seed in seeds:
            r = evaluate_method(method, cfg, device, target_domain, seed)
            all_results[method].append(r)
            print(f"    src={r['source_acc']:.3f}  tgt={r['target_acc']:.3f}  "
                  f"gap={r['domain_gap']:.3f}  f1={r['f1_macro']:.3f}  "
                  f"({r['elapsed_s']:.0f}s)")

    # ── aggregate over seeds ──────────────────────────────────────────────────
    agg: Dict[str, Dict] = {}
    for method, runs in all_results.items():
        agg[method] = {
            "source_acc": float(np.mean([r["source_acc"] for r in runs])),
            "target_acc": float(np.mean([r["target_acc"] for r in runs])),
            "f1_macro":   float(np.mean([r["f1_macro"]   for r in runs])),
            "domain_gap": float(np.mean([r["domain_gap"] for r in runs])),
            "source_acc_std": float(np.std([r["source_acc"] for r in runs])),
            "target_acc_std": float(np.std([r["target_acc"] for r in runs])),
        }

    # ── benchmark table ───────────────────────────────────────────────────────
    print("\n\n" + format_benchmark_table(agg))

    # ── save aggregate results ────────────────────────────────────────────────
    results_path = Path(output_dir) / "benchmark_results.json"
    with open(results_path, "w") as f:
        json.dump({k: {kk: vv for kk, vv in v.items()
                       if not isinstance(vv, torch.nn.Module)}
                   for k, v in agg.items()}, f, indent=2)
    print(f"\n  Results saved → {results_path}")

    # ── visualisations ────────────────────────────────────────────────────────
    print("\n── Generating plots …")

    # 1. Bar chart
    plot_benchmark_bars(
        agg,
        save_path=str(Path(output_dir) / "benchmark_bars.png"),
    )

    # 2. Gap-closed chart
    plot_gap_closed(
        agg,
        save_path=str(Path(output_dir) / "gap_closed.png"),
    )

    # 3. Training curves for each method (last seed)
    for method in methods:
        last_run = all_results[method][-1]
        if last_run.get("history"):
            plot_training_curves(
                last_run["history"],
                method=method.upper(),
                save_path=str(Path(output_dir) / f"curves_{method}.png"),
            )

    # 4. t-SNE comparison: baseline vs best method
    if generate_tsne and "baseline" in all_results and len(all_results["baseline"]) > 0:
        best_method = max(
            [m for m in methods if m != "baseline"],
            key=lambda m: agg[m]["target_acc"],
            default=None,
        )
        for method_name in (["baseline"] + ([best_method] if best_method else [])):
            last_run = all_results[method_name][-1]
            b, c = last_run["backbone"], last_run["classifier"]
            set_seed(42)
            _, src_val, _, tgt_val, _ = build_loaders(cfg, target_domain, 42)
            sf, sl, tf, tl = extract_features_for_tsne(b, src_val, tgt_val, device, 800)
            plot_tsne(
                sf, tf, sl, tl,
                title=f"t-SNE Features — {method_name.upper()}",
                save_path=str(Path(output_dir) / f"tsne_{method_name}.png"),
            )

    # 5. Shift-level degradation sweep (baseline only for speed)
    if shift_sweep and "baseline" in all_results:
        print("\n  Running shift-level sweep (baseline) …")
        shift_curves: Dict[str, Dict[float, float]] = {}
        sweep_levels = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
        for method_name in [m for m in methods if m in ("baseline", "dann", "dann_mmd")]:
            last_run = all_results[method_name][-1]
            curve = sweep_shift_levels(
                last_run["backbone"], last_run["classifier"], device,
                shift_levels=sweep_levels,
                n_test=300, image_size=cfg["data"]["image_size"],
                n_classes=cfg["data"]["n_classes"],
                batch_size=cfg["training"]["batch_size"],
            )
            shift_curves[method_name] = curve
        if shift_curves:
            plot_shift_degradation(
                shift_curves,
                save_path=str(Path(output_dir) / "shift_degradation.png"),
            )

    # ── markdown summary ──────────────────────────────────────────────────────
    _write_markdown_summary(agg, output_dir, n_seeds, target_domain)

    print(f"\n✓ Benchmark complete. Outputs → {output_dir}")
    return agg


def _write_markdown_summary(agg: Dict, output_dir: str,
                              n_seeds: int, target_domain: str):
    lines = [
        "# Sim-to-Real Benchmark Results\n",
        f"- **Target domain**: `{target_domain}`",
        f"- **Seeds**: {n_seeds}\n",
        "## Results Table\n",
        "| Method | Src Acc | Tgt Acc ± std | Domain Gap | Gap Closed | F1 Macro |",
        "|--------|---------|---------------|------------|------------|----------|",
    ]

    baseline = agg.get("baseline", {})
    b_src = baseline.get("source_acc", 1.0)
    b_tgt = baseline.get("target_acc", 0.0)

    for method, m in agg.items():
        closed = compute_gap_closed(b_src, b_tgt, m["source_acc"], m["target_acc"])
        std = m.get("target_acc_std", 0.0)
        lines.append(
            f"| {method} | {m['source_acc']:.1%} | "
            f"{m['target_acc']:.1%} ± {std:.1%} | "
            f"{m['domain_gap']:.1%} | {closed:.1f}% | "
            f"{m['f1_macro']:.1%} |"
        )

    lines += [
        "",
        "## Plots Generated",
        "- `benchmark_bars.png` — source vs target accuracy per method",
        "- `gap_closed.png` — % of domain gap recovered",
        "- `curves_*.png` — training curves per method",
        "- `tsne_baseline.png` / `tsne_<best>.png` — feature embedding",
        "- `shift_degradation.png` — accuracy vs shift intensity",
    ]

    md_path = Path(output_dir) / "README.md"
    md_path.write_text("\n".join(lines))
    print(f"  Markdown summary → {md_path}")


# ─── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run full sim-to-real adaptation benchmark")
    parser.add_argument("--config",        default="configs/config.yaml")
    parser.add_argument("--methods",       nargs="+",
                        default=["baseline", "fine_tuning", "mmd", "dann", "dann_mmd"])
    parser.add_argument("--n-seeds",       type=int, default=3)
    parser.add_argument("--target-domain", default="target_hard",
                        choices=list(DOMAIN_SHIFT_LEVELS.keys()))
    parser.add_argument("--output-dir",    default="outputs/benchmark")
    parser.add_argument("--no-tsne",       action="store_true")
    parser.add_argument("--no-sweep",      action="store_true")
    parser.add_argument("--quick",         action="store_true",
                        help="Smoke-test: 1 seed, 5 epochs, 200 samples")
    args = parser.parse_args()

    cfg = load_config(args.config)

    if args.quick:
        print("\n⚡ Quick mode: overriding epochs/data for smoke test")
        cfg["training"]["epochs"]          = 5
        cfg["fine_tuning"]["epochs"]       = 3
        cfg["data"]["n_synthetic_train"]   = 200
        cfg["data"]["n_synthetic_val"]     = 50
        cfg["data"]["n_real_train"]        = 50
        cfg["training"]["batch_size"]      = 16
        args.n_seeds = 1

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_benchmark(
        cfg=cfg,
        methods=args.methods,
        n_seeds=args.n_seeds,
        target_domain=args.target_domain,
        output_dir=args.output_dir,
        device=device,
        shift_sweep=not args.no_sweep,
        generate_tsne=not args.no_tsne,
    )
