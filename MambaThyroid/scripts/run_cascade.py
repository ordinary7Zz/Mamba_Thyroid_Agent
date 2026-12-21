#!/usr/bin/env python3
"""
Run ThyroidCascadeAgent pipeline with MambaThyroid experts registered at runtime.

ThyroidCascadeAgent tree is not modified; registration happens from this entrypoint.
"""

from __future__ import annotations

import sys
from pathlib import Path

MAMBA_THYROID = Path(__file__).resolve().parents[1]
REPO = MAMBA_THYROID.parent
THYROID = REPO / "ThyroidCascadeAgent"

sys.path.insert(0, str(REPO / "MambaNA"))
sys.path.insert(0, str(MAMBA_THYROID))
sys.path.insert(0, str(THYROID))

from mambathyroid.integration import register_thyroid_cascade_models  # noqa: E402

register_thyroid_cascade_models()

from run_pipeline import main  # noqa: E402


if __name__ == "__main__":
    main()