"""Smoke test: scheme B multitask output shapes."""

from __future__ import annotations

import torch

from mambathyroid import MambaNA_UNet_MULTITASK


def test_multitask_forward_shapes():
    model = MambaNA_UNet_MULTITASK(img_size=224, embed_dim=48, depths=(2, 2, 2, 2))
    model.eval()
    x = torch.rand(2, 3, 224, 224)
    with torch.no_grad():
        seg, bm, tr = model(x)
    assert seg.shape == (2, 1, 224, 224), seg.shape
    assert bm.shape == (2, 1), bm.shape
    assert tr.shape == (2, 5), tr.shape


if __name__ == "__main__":
    test_multitask_forward_shapes()
    print("ok")