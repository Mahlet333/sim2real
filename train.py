"""
train.py
────────
Training entry point for all adaptation methods.

Usage
-----
# Source-only baseline
python train.py --method baseline --epochs 50

# DANN adversarial adaptation
python train.py --method dann --epochs 50 --lambda-domain 1.0

# MMD feature alignment
python train.py --method mmd --epochs 50 --lambda-mmd 0.5

# Supervised fine-tuning (head-only)
python train.py --method fine_tuning --epochs 20 --freeze-backbone

# DANN + MMD combined
python train.py --method dann_mmd --epochs 50
"""

import argparse
import os
import random
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

# ── project imports ────────────────────────────────────────────────────────────
from data.synthetic_generator import make_dataset
from models.backbone import FeatureExtractor
from models.classifier import TaskClassifier
from models.discriminator import DomainDiscriminator
from adaptation.dann import DANNTrainer
from adaptation.mmd import MMDTrainer
from adaptation.fine_tuning import FineTuningTrainer
from evaluation.metrics import evaluate_model, compute_domain_gap, format_benchmark_table
from utils.logger import ExperimentLogger
from utils.checkpoint import save_checkpoint, load_best_state


# ─── Reproducibility ──────────────────────────────────────────────────────────

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


# ─── Config loader ────────────────────────────────────────────────────────────

def load_config(path: str) -> Dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ─── Data loaders ─────────────────────────────────────────────────────────────

def build_loaders(cfg: Dict, target_domain: str = "target_hard"):
    dc   = cfg["data"]
    bsz  = cfg["training"]["batch_size"]
    seed = cfg["training"]["seed"]

    src_train = DataLoader(
        make_dataset("source", "train", dc["n_synthetic_train"],
                     dc["image_size"], seed),
        batch_size=bsz, shuffle=True,  num_workers=0, pin_memory=False)

    src_val = DataLoader(
        make_dataset("source", "val", dc["n_synthetic_val"],
                     dc["image_size"], seed),
        batch_size=bsz, shuffle=False, num_workers=0, pin_memory=False)

    tgt_train = DataLoader(
        make_dataset(target_domain, "train", dc["n_synthetic_train"],
                     dc["image_size"], seed),
        batch_size=bsz, shuffle=True,  num_workers=0, pin_memory=False)

    tgt_val = DataLoader(
        make_dataset(target_domain, "val", dc["n_synthetic_val"],
                     dc["image_size"], seed),
        batch_size=bsz, shuffle=False, num_workers=0, pin_memory=False)

    # small labelled target set for fine-tuning
    tgt_labeled = DataLoader(
        make_dataset(target_domain, "train", dc["n_real_train"],
                     dc["image_size"], seed + 1),
        batch_size=bsz, shuffle=True,  num_workers=0, pin_memory=False)

    return src_train, src_val, tgt_train, tgt_val, tgt_labeled


# ─── Model factory ────────────────────────────────────────────────────────────

def build_models(cfg: Dict, device: torch.device):
    mc = cfg["model"]
    backbone   = FeatureExtractor(
        backbone=mc["backbone"],
        pretrained=mc["pretrained"],
        feature_dim=mc["feature_dim"],
        dropout=mc["dropout"],
    ).to(device)

    classifier = TaskClassifier(
        feature_dim=mc["feature_dim"],
        n_classes=cfg["data"]["n_classes"],
        hidden_dim=mc["hidden_dim"],
        dropout=mc["dropout"],
    ).to(device)

    dc = cfg["dann"]
    discriminator = DomainDiscriminator(
        feature_dim=mc["feature_dim"],
        hidden_dim=dc["discriminator_hidden"],
        n_layers=dc["n_discriminator_layers"],
        alpha=dc["grl_alpha"],
    ).to(device)

    return backbone, classifier, discriminator


# ─── Source-only baseline ─────────────────────────────────────────────────────

def train_baseline(backbone, classifier, src_train, src_val,
                   cfg: Dict, device: torch.device, logger: ExperimentLogger):
    """Train only on source; no adaptation."""
    print("\n[Baseline] Source-only training …")
    tc = cfg["training"]
    criterion = torch.nn.CrossEntropyLoss()
    params = list(backbone.parameters()) + list(classifier.parameters())
    opt    = torch.optim.Adam(params, lr=tc["learning_rate"],
                               weight_decay=tc["weight_decay"])
    sched  = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=tc["epochs"], eta_min=1e-6)

    best_src_acc = 0.0
    best_state   = None
    history      = {"val_source_acc": [], "loss": []}

    from tqdm import tqdm
    for epoch in tqdm(range(tc["epochs"]), desc="Baseline"):
        backbone.train(); classifier.train()
        total_loss = 0; n_steps = 0
        for x, y in src_train:
            x, y = x.to(device), y.to(device)
            logits = classifier(backbone(x))
            loss   = criterion(logits, y)
            opt.zero_grad(); loss.backward(); opt.step()
            total_loss += loss.item(); n_steps += 1
        sched.step()

        val_m = evaluate_model(backbone, classifier, src_val, device,
                               cfg["data"]["n_classes"])
        history["val_source_acc"].append(val_m["accuracy"])
        history["loss"].append(total_loss / n_steps)

        if val_m["accuracy"] > best_src_acc:
            best_src_acc = val_m["accuracy"]
            best_state = {
                "backbone":   {k: v.cpu() for k, v in backbone.state_dict().items()},
                "classifier": {k: v.cpu() for k, v in classifier.state_dict().items()},
            }

        logger.log_metrics(epoch, {"val/source_acc": val_m["accuracy"],
                                   "train/loss": total_loss / n_steps})

    history["best_state"]     = best_state
    history["best_source_acc"] = best_src_acc
    return history


# ─── DANN + MMD combined ──────────────────────────────────────────────────────

def train_dann_mmd(backbone, classifier, discriminator,
                   src_train, src_val, tgt_train, tgt_val,
                   cfg: Dict, device: torch.device, logger: ExperimentLogger):
    """DANN with an additional MMD penalty on the feature layer."""
    from adaptation.mmd import mmd_loss
    import torch.nn as nn
    from tqdm import tqdm
    import math

    print("\n[DANN+MMD] Combined adversarial + MMD training …")
    tc, dc, mc = cfg["training"], cfg["dann"], cfg["mmd"]

    criterion_task   = nn.CrossEntropyLoss()
    criterion_domain = nn.BCEWithLogitsLoss()
    bandwidths       = mc["kernel_bandwidths"]

    params_main = list(backbone.parameters()) + list(classifier.parameters())
    opt_main    = torch.optim.Adam(params_main, lr=tc["learning_rate"],
                                   weight_decay=tc["weight_decay"])
    opt_disc    = torch.optim.Adam(discriminator.parameters(),
                                   lr=dc["discriminator_lr"],
                                   weight_decay=tc["weight_decay"])

    total_steps = tc["epochs"] * len(src_train)
    sched_main  = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_main, T_max=tc["epochs"], eta_min=1e-6)

    best_tgt_acc = 0.0; best_state = None
    history = {"val_source_acc": [], "val_target_acc": [],
               "loss_task": [], "loss_domain": [], "loss_mmd": []}

    for epoch in tqdm(range(tc["epochs"]), desc="DANN+MMD"):
        backbone.train(); classifier.train(); discriminator.train()
        tgt_iter = iter(tgt_train)
        ep_loss_t = ep_loss_d = ep_loss_m = 0; n = 0

        for step, (x_s, y_s) in enumerate(src_train):
            try:   x_t, _ = next(tgt_iter)
            except StopIteration:
                tgt_iter = iter(tgt_train)
                x_t, _ = next(tgt_iter)

            x_s, y_s = x_s.to(device), y_s.to(device)
            x_t = x_t.to(device)

            progress = (epoch * len(src_train) + step) / max(total_steps, 1)
            discriminator.set_progress(progress)

            f_s = backbone(x_s); f_t = backbone(x_t)
            logits_task = classifier(f_s)
            logits_dom_s = discriminator(f_s)
            logits_dom_t = discriminator(f_t)

            L_cls = criterion_task(logits_task, y_s)
            L_dom = (criterion_domain(logits_dom_s, torch.ones(len(x_s), 1, device=device))
                   + criterion_domain(logits_dom_t, torch.zeros(len(x_t), 1, device=device))) * 0.5
            L_mmd = mmd_loss(f_s, f_t, bandwidths)
            L_total = L_cls + dc["lambda_domain"] * L_dom + mc["lambda_mmd"] * L_mmd

            for opt in (opt_main, opt_disc): opt.zero_grad()
            L_total.backward()
            nn.utils.clip_grad_norm_(params_main, 1.0)
            nn.utils.clip_grad_norm_(discriminator.parameters(), 1.0)
            for opt in (opt_main, opt_disc): opt.step()

            ep_loss_t += L_cls.item()
            ep_loss_d += L_dom.item()
            ep_loss_m += L_mmd.item()
            n += 1

        sched_main.step()

        val_src = evaluate_model(backbone, classifier, src_val, device,
                                 cfg["data"]["n_classes"])
        val_tgt = evaluate_model(backbone, classifier, tgt_val, device,
                                 cfg["data"]["n_classes"])

        history["val_source_acc"].append(val_src["accuracy"])
        history["val_target_acc"].append(val_tgt["accuracy"])
        history["loss_task"].append(ep_loss_t / n)
        history["loss_domain"].append(ep_loss_d / n)
        history["loss_mmd"].append(ep_loss_m / n)

        if val_tgt["accuracy"] > best_tgt_acc:
            best_tgt_acc = val_tgt["accuracy"]
            best_state = {
                "backbone":      {k: v.cpu() for k, v in backbone.state_dict().items()},
                "classifier":    {k: v.cpu() for k, v in classifier.state_dict().items()},
                "discriminator": {k: v.cpu() for k, v in discriminator.state_dict().items()},
            }

        logger.log_metrics(epoch, {
            "val/source_acc": val_src["accuracy"],
            "val/target_acc": val_tgt["accuracy"],
            "train/loss_task": ep_loss_t / n,
            "train/loss_mmd":  ep_loss_m / n,
        })

    history["best_target_acc"] = best_tgt_acc
    history["best_state"]      = best_state
    return history


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Sim-to-Real Domain Adaptation Trainer")
    parser.add_argument("--config",        default="configs/config.yaml")
    parser.add_argument("--method",        default="dann",
                        choices=["baseline", "fine_tuning", "mmd", "dann", "dann_mmd"])
    parser.add_argument("--target-domain", default="target_hard",
                        choices=["target_easy", "target_medium", "target_hard"])
    parser.add_argument("--epochs",        type=int,   default=None)
    parser.add_argument("--lr",            type=float, default=None)
    parser.add_argument("--lambda-domain", type=float, default=None)
    parser.add_argument("--lambda-mmd",    type=float, default=None)
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--seed",          type=int,   default=None)
    parser.add_argument("--output-dir",    default="outputs")
    parser.add_argument("--no-save",       action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)

    # CLI overrides
    if args.epochs:        cfg["training"]["epochs"]     = args.epochs
    if args.lr:            cfg["training"]["learning_rate"] = args.lr
    if args.lambda_domain: cfg["dann"]["lambda_domain"]  = args.lambda_domain
    if args.lambda_mmd:    cfg["mmd"]["lambda_mmd"]      = args.lambda_mmd
    if args.seed:          cfg["training"]["seed"]        = args.seed
    if args.freeze_backbone: cfg["fine_tuning"]["freeze_backbone"] = True
    cfg["logging"]["output_dir"] = args.output_dir

    seed = cfg["training"]["seed"]
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Device : {device}")
    print(f"  Method : {args.method}")
    print(f"  Target : {args.target_domain}")
    print(f"  Seed   : {seed}\n")

    logger = ExperimentLogger(
        run_name=f"{args.method}_{args.target_domain}",
        output_dir=args.output_dir,
        config=cfg,
    )

    src_train, src_val, tgt_train, tgt_val, tgt_labeled = build_loaders(
        cfg, args.target_domain)
    backbone, classifier, discriminator = build_models(cfg, device)

    tc = cfg["training"]
    method = args.method

    # ── dispatch ──────────────────────────────────────────────────────────────
    if method == "baseline":
        history = train_baseline(backbone, classifier, src_train, src_val,
                                 cfg, device, logger)
        load_best_state(history["best_state"], backbone, classifier)

    elif method == "dann":
        trainer = DANNTrainer(backbone, classifier, discriminator, device,
                              lambda_domain=cfg["dann"]["lambda_domain"],
                              logger=logger)
        history = trainer.fit(
            src_train, src_val, tgt_train, tgt_val,
            epochs=tc["epochs"], lr=tc["learning_rate"],
            weight_decay=tc["weight_decay"],
            discriminator_lr=cfg["dann"]["discriminator_lr"],
        )
        load_best_state(history["best_state"], backbone, classifier, discriminator)

    elif method == "mmd":
        trainer = MMDTrainer(backbone, classifier, device,
                             lambda_mmd=cfg["mmd"]["lambda_mmd"],
                             bandwidths=cfg["mmd"]["kernel_bandwidths"],
                             logger=logger)
        history = trainer.fit(
            src_train, src_val, tgt_train, tgt_val,
            epochs=tc["epochs"], lr=tc["learning_rate"],
            weight_decay=tc["weight_decay"],
        )
        load_best_state(history["best_state"], backbone, classifier)

    elif method == "fine_tuning":
        # Step 1: pre-train on source
        print("\n  [Step 1/2] Pre-training on source …")
        pre_history = train_baseline(backbone, classifier, src_train, src_val,
                                     cfg, device, logger)
        load_best_state(pre_history["best_state"], backbone, classifier)

        # Step 2: fine-tune on labelled target
        print("\n  [Step 2/2] Fine-tuning on labelled target …")
        ft_cfg = cfg["fine_tuning"]
        trainer = FineTuningTrainer(
            backbone, classifier, device,
            freeze_backbone=ft_cfg["freeze_backbone"],
            logger=logger,
        )
        history = trainer.fit(
            tgt_labeled, src_val, tgt_val,
            epochs=ft_cfg["epochs"], lr=ft_cfg["learning_rate"],
        )
        load_best_state(history["best_state"], backbone, classifier)

    elif method == "dann_mmd":
        history = train_dann_mmd(backbone, classifier, discriminator,
                                  src_train, src_val, tgt_train, tgt_val,
                                  cfg, device, logger)
        load_best_state(history["best_state"], backbone, classifier, discriminator)

    else:
        print(f"Unknown method: {method}"); sys.exit(1)

    # ── final evaluation ──────────────────────────────────────────────────────
    print("\n── Final Evaluation ──────────────────────────────────────────")
    src_final = evaluate_model(backbone, classifier, src_val, device,
                               cfg["data"]["n_classes"])
    tgt_final = evaluate_model(backbone, classifier, tgt_val, device,
                               cfg["data"]["n_classes"])
    gap = compute_domain_gap(src_final["accuracy"], tgt_final["accuracy"])

    summary = {
        "method":         method,
        "target_domain":  args.target_domain,
        "source_acc":     src_final["accuracy"],
        "target_acc":     tgt_final["accuracy"],
        "domain_gap":     gap["domain_gap"],
        "f1_macro":       tgt_final["f1_macro"],
        "f1_weighted":    tgt_final["f1_weighted"],
        "seed":           seed,
    }
    logger.log_summary(summary)

    # ── save checkpoint ───────────────────────────────────────────────────────
    if not args.no_save:
        ckpt_path = logger.checkpoint_path("best.pt")
        save_checkpoint(
            ckpt_path, backbone, classifier,
            discriminator=(discriminator if method in ("dann", "dann_mmd") else None),
            epoch=tc["epochs"],
            metrics=summary,
            config=cfg,
        )

    print(f"\n  Elapsed: {logger.elapsed()}")
    return summary


if __name__ == "__main__":
    main()
