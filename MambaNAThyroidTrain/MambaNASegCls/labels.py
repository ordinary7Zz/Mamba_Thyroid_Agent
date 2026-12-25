"""Label JSON parsing aligned with MambaNAThyroid/pipeline/cascade.py."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Optional


def load_stem_labels(
    label_file: Path | str,
    label_key: str = "malignancy",
) -> dict[str, Any]:
    """
    Returns stem -> raw label value (int, str, etc.).
    Supports dict {"0001.jpg": 0} or list[{"filename": "...", "malignancy": 0}].
    """
    path = Path(label_file)
    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    labels: dict[str, Any] = {}
    if isinstance(raw, dict):
        labels = {Path(k).stem: v for k, v in raw.items()}
    elif isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                continue
            fname = item.get("filename", "")
            if fname:
                labels[Path(fname).stem] = item.get(label_key)
    else:
        raise ValueError(f"Unsupported label JSON top-level type: {type(raw)}")
    return labels


def malignancy_to_float(value: Any) -> Optional[float]:
    """Map label to float 0/1 for BCE. Returns None if unknown / missing."""
    if value is None:
        return None
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)):
        if value in (0, 1):
            return float(value)
        if value in (0.0, 1.0):
            return float(value)
        return None
    if isinstance(value, str):
        s = value.strip().lower()
        if s in ("0", "benign", "良性", "b"):
            return 0.0
        if s in ("1", "malignant", "恶性", "m"):
            return 1.0
    return None


def coerce_stem_binary(labels: Mapping[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for stem, raw in labels.items():
        v = malignancy_to_float(raw)
        if v is not None:
            out[stem] = v
    return out