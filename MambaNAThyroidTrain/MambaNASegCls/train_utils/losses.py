"""Losses aligned with ThyroidAgent dino_unet_multitask/utils/loss.py (BM + seg)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def structure_loss(pred: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weit = 1 + 5 * torch.abs(F.avg_pool2d(mask, 31, stride=1, padding=15) - mask)
    wbce = F.binary_cross_entropy_with_logits(pred, mask, reduction="none")
    wbce = (weit * wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))

    pred_sigmoid = torch.sigmoid(pred)
    inter = ((pred_sigmoid * mask) * weit).sum(dim=(2, 3))
    union = ((pred_sigmoid + mask) * weit).sum(dim=(2, 3))
    wiou = 1 - (inter + 1) / (union - inter + 1)
    return (wbce + wiou).mean()


def benign_malignant_loss_gla(
    predict: torch.Tensor,
    target: torch.Tensor,
    p_pos: float,
    p_neg: float,
    tau: float = 1.0,
) -> torch.Tensor:
    if target.dim() == 2:
        target = target.squeeze(1)

    epsilon = 1e-8
    p_pos = max(float(p_pos), epsilon)
    p_neg = max(float(p_neg), epsilon)
    logit_adjust = tau * (np.log(p_pos) - np.log(p_neg))
    adjusted_logits = predict.squeeze(1) + logit_adjust
    adjusted_logits = torch.clamp(adjusted_logits, min=-100, max=100)
    return F.binary_cross_entropy_with_logits(adjusted_logits, target.float())