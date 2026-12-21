"""Smoke test for scheme B multitask shapes (requires MambaNA on PYTHONPATH / basicsr)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "MambaNA"))

from mambathyroid import MambaNA_UNet_MULTITASK  # noqa: E402


def test_multitask_forward_shapes():
    model = MambaNA_UNet_MULTITASK(img_size=224, embed_dim=48, depths=(2, 2, 2, 2))
    model.eval()
    x = torch.rand(2, 3, 224, 224)
    with torch.no_grad():
        seg, bm, tr = model(x)
    assert seg.shape == (2, 1, 224, 224), seg.shape
    assert bm.shape == (2, 1), bm.shape
    assert tr.shape == (2, 5), tr.shape