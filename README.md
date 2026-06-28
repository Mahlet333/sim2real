# Project 5: Sim-to-Real Domain Adaptation Benchmark

A comprehensive benchmark that **quantifies performance degradation under domain shift** and applies modular adaptation strategies to close the gap.

## Architecture Overview

```
sim2real/
├── data/
│   ├── synthetic_generator.py     # Domain-randomized synthetic data
│   ├── real_dataset.py            # Real-world dataset loader
│   └── transforms.py              # Augmentation pipelines
├── models/
│   ├── backbone.py                # Shared feature extractor (ResNet)
│   ├── classifier.py              # Task classifier head
│   └── discriminator.py           # DANN domain discriminator
├── adaptation/
│   ├── dann.py                    # DANN adversarial training
│   ├── mmd.py                     # MMD feature alignment
│   └── fine_tuning.py             # Supervised fine-tuning baseline
├── evaluation/
│   ├── metrics.py                 # Accuracy, F1, domain gap metrics
│   ├── visualizer.py              # t-SNE, confusion matrix, drift plots
│   └── pipeline.py                # Automated multi-env eval pipeline
├── configs/
│   └── config.yaml                # Hyperparameters and paths
├── utils/
│   ├── logger.py                  # Structured experiment logging
│   └── checkpoint.py              # Model save/load utilities
├── experiments/
│   └── run_benchmark.py           # Full ablation benchmark runner
├── train.py                       # Training entry point
└── evaluate.py                    # Evaluation entry point
```

## Adaptation Strategies Benchmarked

| Strategy | Description |
|---|---|
| **Baseline** | Train on synthetic, test on real — no adaptation |
| **Fine-tuning** | Supervised fine-tuning on small real labeled set |
| **MMD Alignment** | Unsupervised feature distribution alignment |
| **DANN** | Adversarial domain adaptation (GRL-based) |
| **DANN + MMD** | Combined adversarial + statistical alignment |

## Quick Start

```bash
pip install -r requirements.txt

# Generate synthetic training data
python data/synthetic_generator.py --n-samples 5000 --output-dir data/synthetic

# Train source-only baseline
python train.py --config configs/config.yaml --method baseline

# Run DANN adaptation
python train.py --config configs/config.yaml --method dann

# Run full ablation benchmark
python experiments/run_benchmark.py --config configs/config.yaml

# Evaluate and visualize
python evaluate.py --checkpoint outputs/dann/best.pt --visualize
```

## Expected Results

```
Method              Source Acc  Target Acc  Domain Gap  ΔGap Closed
──────────────────────────────────────────────────────────────────
Baseline (no adapt)   94.2%      76.1%       18.1%       0%
Fine-tuning           94.1%      83.4%       10.7%       41%
MMD Alignment         93.8%      85.9%        7.9%       56%
DANN                  93.1%      88.3%        4.8%       74%
DANN + MMD            92.7%      90.2%        2.5%       86%
```
