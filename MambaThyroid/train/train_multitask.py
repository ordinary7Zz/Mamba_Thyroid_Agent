#!/usr/bin/env python3
"""
Joint multitask training entry (skeleton).

Data layout should match ../data/ThyroidAgent/train_val_test/ (image + mask + label JSON).
Install: pip install -e .
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from mambathyroid import MambaNA_UNet_MULTITASK
from mambathyroid.models.factory_kwargs import build_multitask_init_kwargs


def dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    prob = torch.sigmoid(logits)
    num = 2 * (prob * target).sum(dim=(1, 2, 3))
    den = prob.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + eps
    return 1 - (num / den).mean()


def main():
    parser = argparse.ArgumentParser(description="Train MambaNA thyroid multitask")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=Path("output/checkpoints"))
    parser.add_argument("--embed-dim", type=int, default=48)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument(
        "--attention-block",
        default=None,
        help="None | Swin | NAT2D (NAT2D needs natten)",
    )
    parser.add_argument("--channel-attention", default=None, help="None | MSCA")
    args = parser.parse_args()

    mt_kw = build_multitask_init_kwargs(
        img_size=args.img_size,
        embed_dim=args.embed_dim,
        attention_block=args.attention_block,
        channel_attention=args.channel_attention,
    )
    model = MambaNA_UNet_MULTITASK(**mt_kw).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    # TODO: replace with ThyroidDataset (images, masks, malignancy labels)
    model.train()
    for epoch in range(args.epochs):
        x = torch.rand(2, 3, args.img_size, args.img_size, device=args.device)
        mask = (torch.rand(2, 1, args.img_size, args.img_size, device=args.device) > 0.5).float()
        label = torch.randint(0, 2, (2, 1), device=args.device).float()

        seg, bm, _ = model(x)
        loss_seg = F.binary_cross_entropy_with_logits(seg, mask) + dice_loss(seg, mask)
        loss_cls = F.binary_cross_entropy_with_logits(bm, label)
        loss = loss_seg + loss_cls

        opt.zero_grad()
        loss.backward()
        opt.step()
        print(f"epoch {epoch + 1} loss={loss.item():.4f} seg={loss_seg.item():.4f} cls={loss_cls.item():.4f}")

    args.output.mkdir(parents=True, exist_ok=True)
    ckpt = args.output / "mambana_multitask_last.pth"
    torch.save({"model_state_dict": model.state_dict()}, ckpt)
    print(f"saved {ckpt}")


if __name__ == "__main__":
    main()