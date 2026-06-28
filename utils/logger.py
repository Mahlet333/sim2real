"""
utils/logger.py
───────────────
Lightweight structured experiment logger.
Writes JSON-lines to disk and prints a clean console summary.
No external dependencies (no wandb / mlflow required).
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional


class ExperimentLogger:
    """
    Parameters
    ----------
    run_name   : human-readable experiment identifier
    output_dir : root directory for all run artefacts
    config     : hyperparameter dict to snapshot at init
    """

    def __init__(
        self,
        run_name:   str,
        output_dir: str = "outputs",
        config:     Optional[Dict] = None,
    ):
        self.run_name   = run_name
        self.start_time = time.time()
        timestamp       = datetime.now().strftime("%Y%m%d_%H%M%S")

        self.run_dir = Path(output_dir) / f"{run_name}_{timestamp}"
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.log_path    = self.run_dir / "metrics.jsonl"
        self.config_path = self.run_dir / "config.json"

        if config:
            self.config_path.write_text(json.dumps(config, indent=2))
            print(f"  Config saved → {self.config_path}")

        print(f"\n{'═'*60}")
        print(f"  Run : {run_name}")
        print(f"  Dir : {self.run_dir}")
        print(f"{'═'*60}\n")

        self._epoch_data: list = []

    # ── metric logging ────────────────────────────────────────────────────────

    def log_metrics(self, epoch: int, metrics: Dict[str, Any]):
        row = {"epoch": epoch, "elapsed_s": round(time.time() - self.start_time, 1),
               **metrics}
        self._epoch_data.append(row)
        with self.log_path.open("a") as f:
            f.write(json.dumps(row) + "\n")

    def log_summary(self, summary: Dict[str, Any]):
        """Write final summary JSON (e.g. best accuracies, gap-closed %)."""
        path = self.run_dir / "summary.json"
        path.write_text(json.dumps(summary, indent=2))
        print(f"\n  Summary saved → {path}")
        print(f"{'─'*50}")
        for k, v in summary.items():
            if isinstance(v, float):
                print(f"  {k:<30} {v:.4f}")
            else:
                print(f"  {k:<30} {v}")
        print(f"{'─'*50}")

    # ── checkpoint helpers ────────────────────────────────────────────────────

    def checkpoint_path(self, name: str = "best.pt") -> str:
        return str(self.run_dir / name)

    # ── history loading (for re-plotting) ─────────────────────────────────────

    @classmethod
    def load_history(cls, metrics_path: str) -> list:
        rows = []
        with open(metrics_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows

    def elapsed(self) -> str:
        s = time.time() - self.start_time
        m, sec = divmod(int(s), 60)
        h, m   = divmod(m, 60)
        return f"{h:02d}:{m:02d}:{sec:02d}"

    def __repr__(self):
        return f"ExperimentLogger(run={self.run_name}, dir={self.run_dir})"
