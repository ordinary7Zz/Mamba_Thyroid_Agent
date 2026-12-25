"""Native I/O types for MambaNAThyroid (no dependency on ThyroidCascadeAgent)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class SegPrediction:
    model_name: str
    mask: np.ndarray
    confidence_map: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ClsPrediction:
    model_name: str
    predictions: dict[str, float]
    top_class: str
    top_confidence: float
    metadata: dict[str, Any] = field(default_factory=dict)