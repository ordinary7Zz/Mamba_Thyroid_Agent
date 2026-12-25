"""Load MambaNA SR (BasicSR) weights into mambanasegcls encoder."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


def _extract_state_dict(checkpoint: Any) -> dict[str, torch.Tensor]:
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint must be a dict")
    for key in ("params_ema", "params", "model_state_dict", "state_dict"):
        if key in checkpoint and isinstance(checkpoint[key], dict):
            return checkpoint[key]
    return checkpoint


def load_mamba_sr_encoder(encoder: nn.Module, checkpoint_path: str | Path) -> dict[str, Any]:
    """
    Load conv_first / patch_embed / layers / norm / conv_after_body from mamba_sr net_g.
    Heads (seg/cls) and thyroid-specific modules stay randomly initialized.
    """
    path = Path(checkpoint_path)
    raw = torch.load(path, map_location="cpu")
    sd = _extract_state_dict(raw)

    enc_sd = encoder.state_dict()
    transfer: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        nk = k
        for prefix in ("module.", "net_g.", "encoder.", "model."):
            if nk.startswith(prefix):
                nk = nk[len(prefix) :]
        if nk in enc_sd and enc_sd[nk].shape == v.shape:
            transfer[nk] = v

    incompatible = encoder.load_state_dict(transfer, strict=False)
    return {
        "path": str(path),
        "matched_keys": len(transfer),
        "missing_keys": list(incompatible.missing_keys),
        "unexpected_keys": list(incompatible.unexpected_keys),
    }