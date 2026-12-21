"""GLA (logit adjustment) stats from training label JSON."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional, TextIO

import numpy as np


def log_print(message: str, log_file: Optional[TextIO] = None) -> None:
    print(message, end="")
    if log_file is not None:
        log_file.write(message)
        log_file.flush()


def _load_label_items(path: str | Path) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, dict):
        return [v for v in raw.values() if isinstance(v, dict)]
    if isinstance(raw, list):
        return [x for x in raw if isinstance(x, dict)]
    raise ValueError("label JSON must be dict or list")


def _auto_gla_tau(p_neg: float, p_pos: float, gla_tau: Optional[float], log_file=None) -> float:
    if gla_tau is not None:
        return float(gla_tau)
    imbalance = abs(p_pos - p_neg)
    if imbalance < 0.1:
        tau = 0.3
    elif imbalance < 0.2:
        tau = 0.5
    else:
        tau = 1.0
    log_print(f"Auto GLA tau={tau:.2f} (imbalance={imbalance:.3f})\n", log_file)
    return tau


def gla_params_malignancy(
    train_label_path: str | Path | None,
    gla_tau: Optional[float] = None,
    log_file=None,
) -> tuple[float, float, float]:
    """Returns (p_benign, p_malignant, tau) for benign_malignant_loss_gla."""
    if not train_label_path:
        return 0.5, 0.5, gla_tau if gla_tau is not None else 0.5

    items = _load_label_items(train_label_path)
    benign_count = sum(1 for item in items if item.get("malignancy") == 0)
    malignant_count = sum(1 for item in items if item.get("malignancy") == 1)
    total = benign_count + malignant_count
    eps = 1e-8
    if total > 0:
        p_benign = (benign_count + eps) / (total + 2 * eps)
        p_malignant = (malignant_count + eps) / (total + 2 * eps)
    else:
        p_benign, p_malignant = 0.5, 0.5

    log_print(
        f"Train BM: benign={benign_count} ({p_benign:.2%}), "
        f"malignant={malignant_count} ({p_malignant:.2%})\n",
        log_file,
    )
    tau = _auto_gla_tau(p_benign, p_malignant, gla_tau, log_file)
    log_print(
        f"GLA: p_benign={p_benign:.4f}, p_malignant={p_malignant:.4f}, tau={tau:.2f}\n",
        log_file,
    )
    return p_benign, p_malignant, tau