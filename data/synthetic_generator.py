"""
synthetic_generator.py
─────────────────────
Domain-randomized synthetic dataset generator.

Simulates a visual classification task (e.g., industrial surface inspection)
with controllable domain shift parameters. Each sample is a procedurally
generated image with randomized:
  - Background textures and colors
  - Lighting direction and intensity
  - Gaussian noise levels
  - Color jitter (brightness / contrast / hue / saturation)
  - Blur kernel sizes
  - Object pose perturbations

The shift_level parameter [0, 1] controls how far the generated distribution
is from the "clean" source domain — used to create target_easy / medium / hard
environments for the multi-environment eval pipeline.
"""

import argparse
import os
import random
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter
from torch.utils.data import Dataset
from torchvision import transforms


# ─── Shape primitives ────────────────────────────────────────────────────────

SHAPE_CLASSES = [
    "circle", "square", "triangle", "pentagon", "hexagon",
    "cross", "star", "diamond", "arrow", "ring",
]

CLASS_TO_IDX = {name: i for i, name in enumerate(SHAPE_CLASSES)}


def _draw_shape(draw: ImageDraw.Draw, shape: str, cx: int, cy: int,
                size: int, color: Tuple[int, int, int]) -> None:
    """Render a 2-D geometric primitive on a PIL ImageDraw canvas."""
    r = size // 2
    if shape == "circle":
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color)

    elif shape == "square":
        draw.rectangle([cx - r, cy - r, cx + r, cy + r], fill=color)

    elif shape == "triangle":
        pts = [(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r)]
        draw.polygon(pts, fill=color)

    elif shape == "pentagon":
        pts = [
            (cx + r * np.cos(2 * np.pi * k / 5 - np.pi / 2),
             cy + r * np.sin(2 * np.pi * k / 5 - np.pi / 2))
            for k in range(5)
        ]
        draw.polygon(pts, fill=color)

    elif shape == "hexagon":
        pts = [
            (cx + r * np.cos(2 * np.pi * k / 6),
             cy + r * np.sin(2 * np.pi * k / 6))
            for k in range(6)
        ]
        draw.polygon(pts, fill=color)

    elif shape == "cross":
        w = max(4, r // 3)
        draw.rectangle([cx - w, cy - r, cx + w, cy + r], fill=color)
        draw.rectangle([cx - r, cy - w, cx + r, cy + w], fill=color)

    elif shape == "star":
        n, inner = 5, r * 0.4
        pts = []
        for k in range(10):
            rad = r if k % 2 == 0 else inner
            angle = np.pi * k / 5 - np.pi / 2
            pts.append((cx + rad * np.cos(angle), cy + rad * np.sin(angle)))
        draw.polygon(pts, fill=color)

    elif shape == "diamond":
        pts = [(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)]
        draw.polygon(pts, fill=color)

    elif shape == "arrow":
        w = max(4, r // 4)
        draw.rectangle([cx - r, cy - w, cx + r // 3, cy + w], fill=color)
        draw.polygon([(cx + r // 3, cy - r // 2),
                      (cx + r, cy),
                      (cx + r // 3, cy + r // 2)], fill=color)

    elif shape == "ring":
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color)
        inner = max(4, r // 3)
        bg = (200, 200, 200)  # will be partially overwritten by noise
        draw.ellipse([cx - inner, cy - inner, cx + inner, cy + inner], fill=bg)


# ─── Single-image synthesizer ─────────────────────────────────────────────────

class ImageSynthesizer:
    """
    Produces a single (image, label) pair with configurable domain shift.

    Parameters
    ----------
    image_size : int
        Square image side length in pixels.
    shift_level : float
        In [0, 1]. 0 = clean source domain; 1 = maximally shifted target.
    seed : Optional[int]
        RNG seed for reproducibility.
    """

    def __init__(self, image_size: int = 224, shift_level: float = 0.0,
                 seed: Optional[int] = None):
        self.image_size = image_size
        self.shift_level = np.clip(shift_level, 0.0, 1.0)
        self.rng = np.random.default_rng(seed)
        self.py_rng = random.Random(seed)

    # ── helpers ──────────────────────────────────────────────────────────────

    def _background_color(self) -> Tuple[int, int, int]:
        if self.shift_level < 0.3:
            # source: mostly light grays
            base = int(self.rng.integers(200, 240))
            noise = int(self.rng.integers(0, 20))
            return (base, base + noise, base)
        elif self.shift_level < 0.7:
            # medium: varied grays and subtle colors
            r = int(self.rng.integers(150, 230))
            g = int(self.rng.integers(150, 230))
            b = int(self.rng.integers(150, 230))
            return (r, g, b)
        else:
            # hard: arbitrary backgrounds
            return tuple(int(v) for v in self.rng.integers(30, 220, size=3))

    def _object_color(self, label: int) -> Tuple[int, int, int]:
        """Base hue anchored to label, perturbed by shift level."""
        base_hues = np.linspace(0, 300, len(SHAPE_CLASSES))
        hue = base_hues[label]
        hue_jitter = self.rng.uniform(-30, 30) * self.shift_level
        hue = (hue + hue_jitter) % 360

        # HSV → RGB (simplified)
        h = hue / 60
        x = 1 - abs(h % 2 - 1)
        s = 0.7 + 0.3 * (1 - self.shift_level)
        v = 0.6 + 0.3 * self.rng.uniform()

        i = int(h)
        rgb_map = [
            (v, x * v, 0), (x * v, v, 0), (0, v, x * v),
            (0, x * v, v), (x * v, 0, v), (v, 0, x * v),
        ]
        r, g, b = rgb_map[i % 6]
        s_factor = s + (1 - s)
        return (
            int(np.clip((r * s + (1 - s)) * v * 255, 0, 255)),
            int(np.clip((g * s + (1 - s)) * v * 255, 0, 255)),
            int(np.clip((b * s + (1 - s)) * v * 255, 0, 255)),
        )

    def _add_noise(self, img_array: np.ndarray) -> np.ndarray:
        noise_std = self.shift_level * 0.12 * 255
        if noise_std > 1.0:
            noise = self.rng.normal(0, noise_std, img_array.shape)
            img_array = np.clip(img_array + noise, 0, 255).astype(np.uint8)
        return img_array

    def _add_texture_overlay(self, img: Image.Image) -> Image.Image:
        """Simulates surface texture via random dot/stripe patterns."""
        if self.shift_level < 0.3:
            return img
        arr = np.array(img).astype(np.float32)
        h, w = arr.shape[:2]

        if self.py_rng.random() < self.shift_level * 0.6:
            # horizontal stripe texture
            freq = self.rng.integers(8, 24)
            stripe = np.sin(np.linspace(0, freq * np.pi, h))[:, None, None]
            strength = self.shift_level * 20
            arr += stripe * strength

        if self.py_rng.random() < self.shift_level * 0.4:
            # random dot texture
            n_dots = int(self.shift_level * 500)
            xs = self.rng.integers(0, w, n_dots)
            ys = self.rng.integers(0, h, n_dots)
            arr[ys, xs] = self.rng.integers(50, 200, (n_dots, 3))

        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

    def _apply_blur(self, img: Image.Image) -> Image.Image:
        if self.shift_level > 0.4 and self.py_rng.random() < self.shift_level * 0.5:
            radius = self.shift_level * 1.5
            img = img.filter(ImageFilter.GaussianBlur(radius=radius))
        return img

    def _apply_brightness(self, img: Image.Image) -> Image.Image:
        from PIL import ImageEnhance
        if self.shift_level > 0.2:
            factor = self.rng.uniform(
                1.0 - self.shift_level * 0.5,
                1.0 + self.shift_level * 0.5,
            )
            img = ImageEnhance.Brightness(img).enhance(factor)
        return img

    # ── public API ───────────────────────────────────────────────────────────

    def synthesize(self, label: Optional[int] = None
                   ) -> Tuple[Image.Image, int]:
        """
        Returns
        -------
        (PIL.Image, label)  —  image in RGB mode, label in [0, n_classes).
        """
        if label is None:
            label = int(self.rng.integers(0, len(SHAPE_CLASSES)))

        size = self.image_size
        bg = self._background_color()
        img = Image.new("RGB", (size, size), bg)
        draw = ImageDraw.Draw(img)

        # object position + scale
        margin = size // 6
        cx = int(self.rng.integers(margin + size // 4, size - margin - size // 4))
        cy = int(self.rng.integers(margin + size // 4, size - margin - size // 4))
        obj_size = int(self.rng.integers(size // 5, size // 2.5))
        obj_size = max(20, min(obj_size, size - 2 * margin))

        # pose perturbation (baked into cx/cy shift for 2-D shapes)
        pose_noise = int(self.shift_level * size * 0.1)
        cx += int(self.rng.integers(-pose_noise, pose_noise + 1))
        cy += int(self.rng.integers(-pose_noise, pose_noise + 1))
        cx = int(np.clip(cx, margin, size - margin))
        cy = int(np.clip(cy, margin, size - margin))

        color = self._object_color(label)
        _draw_shape(draw, SHAPE_CLASSES[label], cx, cy, obj_size, color)

        # post-processing
        img = self._add_texture_overlay(img)
        arr = self._add_noise(np.array(img))
        img = Image.fromarray(arr)
        img = self._apply_blur(img)
        img = self._apply_brightness(img)

        return img, label


# ─── PyTorch Dataset ──────────────────────────────────────────────────────────

class SyntheticDataset(Dataset):
    """
    On-the-fly synthetic image dataset.

    Parameters
    ----------
    n_samples     : total dataset size
    image_size    : square image dimension
    shift_level   : domain shift intensity [0, 1]
    transform     : optional torchvision transform pipeline
    seed          : base RNG seed; each sample uses seed + sample_index
    """

    def __init__(self, n_samples: int = 5000, image_size: int = 224,
                 shift_level: float = 0.0,
                 transform=None, seed: int = 42):
        self.n_samples = n_samples
        self.image_size = image_size
        self.shift_level = shift_level
        self.transform = transform
        self.base_seed = seed
        self.n_classes = len(SHAPE_CLASSES)

        # Pre-assign labels for balanced distribution
        repeats = n_samples // self.n_classes + 1
        labels = (list(range(self.n_classes)) * repeats)[:n_samples]
        self.rng = np.random.default_rng(seed)
        self.rng.shuffle(labels)
        self.labels = labels

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int):
        synth = ImageSynthesizer(
            image_size=self.image_size,
            shift_level=self.shift_level,
            seed=self.base_seed + idx,
        )
        img, label = synth.synthesize(label=self.labels[idx])

        if self.transform:
            img = self.transform(img)
        else:
            img = transforms.ToTensor()(img)

        return img, label


# ─── Dataset factory ──────────────────────────────────────────────────────────

DOMAIN_SHIFT_LEVELS = {
    "source":        0.00,
    "target_easy":   0.25,
    "target_medium": 0.50,
    "target_hard":   1.00,
}


def get_transform(split: str = "train", image_size: int = 224) -> transforms.Compose:
    """Standard ImageNet-style preprocessing."""
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )
    if split == "train":
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
            transforms.ToTensor(),
            normalize,
        ])
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        normalize,
    ])


def make_dataset(domain: str, split: str = "train", n_samples: int = 5000,
                 image_size: int = 224, seed: int = 42) -> SyntheticDataset:
    """
    Convenience factory.

    Parameters
    ----------
    domain  : one of DOMAIN_SHIFT_LEVELS keys or a float string
    split   : "train" | "val" | "test"
    """
    if domain in DOMAIN_SHIFT_LEVELS:
        shift = DOMAIN_SHIFT_LEVELS[domain]
    else:
        shift = float(domain)

    transform = get_transform(split, image_size)
    # offset seed so train/val/test don't overlap
    split_offsets = {"train": 0, "val": 100_000, "test": 200_000}
    return SyntheticDataset(
        n_samples=n_samples,
        image_size=image_size,
        shift_level=shift,
        transform=transform,
        seed=seed + split_offsets.get(split, 0),
    )


# ─── CLI: pre-generate and save to disk ──────────────────────────────────────

def save_dataset(domain: str, split: str, n_samples: int,
                 output_dir: str, image_size: int = 224, seed: int = 42):
    """Materialise a dataset to disk as PNG images + labels.npy."""
    out = Path(output_dir) / domain / split
    out.mkdir(parents=True, exist_ok=True)

    labels_path = out / "labels.npy"
    if labels_path.exists():
        print(f"  [skip] {out} already exists")
        return

    shift = DOMAIN_SHIFT_LEVELS.get(domain, float(domain))
    synth_master = ImageSynthesizer(image_size=image_size, shift_level=shift, seed=seed)

    print(f"  Generating {n_samples} images → {out}")
    all_labels = []
    repeats = n_samples // len(SHAPE_CLASSES) + 1
    base_labels = (list(range(len(SHAPE_CLASSES))) * repeats)[:n_samples]
    rng = np.random.default_rng(seed)
    rng.shuffle(base_labels)

    for i in range(n_samples):
        s = ImageSynthesizer(image_size=image_size, shift_level=shift, seed=seed + i)
        img, lbl = s.synthesize(label=base_labels[i])
        img.save(out / f"{i:06d}.png")
        all_labels.append(lbl)

    np.save(labels_path, np.array(all_labels))
    print(f"  Saved labels → {labels_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic domain adaptation data")
    parser.add_argument("--n-samples", type=int, default=5000)
    parser.add_argument("--n-val",     type=int, default=500)
    parser.add_argument("--output-dir", default="data/synthetic")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--seed",       type=int, default=42)
    args = parser.parse_args()

    domains = list(DOMAIN_SHIFT_LEVELS.keys())
    for domain in domains:
        print(f"\nDomain: {domain}  (shift={DOMAIN_SHIFT_LEVELS[domain]:.2f})")
        save_dataset(domain, "train", args.n_samples, args.output_dir,
                     args.image_size, args.seed)
        save_dataset(domain, "val",   args.n_val,     args.output_dir,
                     args.image_size, args.seed)

    print("\n✓ Synthetic dataset generation complete.")
