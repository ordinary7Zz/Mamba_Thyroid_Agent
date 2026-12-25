#!/usr/bin/env python3
"""
MambaNA thyroid multitask training (seg + BM), aligned with dino train_multitask_gamtl.py.

Default: joint seg+bm per batch. Optional GA-MTL via --task-schedule seg,bm.
"""

from __future__ import annotations

import argparse
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.optim as opt
import tensorboardX
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from mambanasegcls import MambaNA_UNet_MULTITASK
from mambanasegcls.models.factory_kwargs import build_multitask_init_kwargs

from dataset import ThyroidMultitaskDataset
from train_utils.gla import gla_params_malignancy, log_print
from train_utils.losses import benign_malignant_loss_gla, structure_loss
from train_utils.metrics import evaluate_model
from train_utils.pretrained import load_mamba_sr_encoder


def seed_torch(seed: int = 1024) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _reset_iter(dataloader):
    return iter(dataloader)


def _next_batch(it, dataloader):
    try:
        return next(it), it
    except StopIteration:
        it = _reset_iter(dataloader)
        return next(it), it


def _new_metrics_to_legacy(results: dict) -> tuple[float, float, dict]:
    dice = float(results.get("Dice", {}).get("mean", 0.0))
    hd95 = float(results.get("HD95", {}).get("mean", 0.0))
    malignancy = results.get("Malignancy", {}) or {}
    bm_m = {k: float(v.get("mean", 0.0)) for k, v in malignancy.items() if isinstance(v, dict)}
    bm_m.setdefault("f1_score", bm_m.get("f1", 0.0))
    return dice, hd95, bm_m


def _bm_loss_on_batch(pred_bm, malignancy, device, p_benign, p_malignant, gla_tau):
    y = torch.as_tensor(malignancy, device=device)
    if y.dim() == 0:
        y = y.unsqueeze(0)
    valid = y != -1
    if not valid.any():
        return pred_bm.sum() * 0.0
    y = y[valid].float()
    pred = pred_bm[valid]
    if pred.dim() == 1:
        pred = pred.unsqueeze(1)
    return benign_malignant_loss_gla(pred, y, p_pos=p_malignant, p_neg=p_benign, tau=gla_tau)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train MambaNA multitask (seg + BM)")
    p.add_argument("--method", type=str, default="mambana_multitask")
    p.add_argument("--train_image_path", type=str, default=None)
    p.add_argument("--train_mask_path", type=str, default=None)
    p.add_argument("--train_label_path", type=str, default=None)
    p.add_argument("--test_image_paths", type=str, nargs="+", default=None)
    p.add_argument("--test_mask_paths", type=str, nargs="+", default=None)
    p.add_argument("--test_label_paths", type=str, nargs="+", default=None)
    p.add_argument("--test_dataset_names", type=str, nargs="+", default=None)

    p.add_argument("--epoch", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=5e-4)
    p.add_argument("--batch_size", type=int, default=12)
    p.add_argument("--dir_checkpoint", type=str, default="output/checkpoints")
    p.add_argument("--checkpoint_interval", type=int, default=10)
    p.add_argument("--eval_interval", type=int, default=10)
    p.add_argument("--dataset_name", type=str, default="mambana_multitask")
    p.add_argument("--export", type=Path, default=None, help="Copy best/last ckpt for pipeline")
    p.add_argument("--seed", type=int, default=1024)

    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--embed_dim", type=int, default=48)
    p.add_argument("--attention-block", default=None)
    p.add_argument("--channel-attention", default=None)
    p.add_argument("--use_dilation", type=str, default="False")
    p.add_argument("--pretrained_encoder", type=str, default=None, help="mamba_sr net_g .pth")

    p.add_argument("--cuda_device", type=int, default=0)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--seg_weight", type=float, default=1.0)
    p.add_argument("--bm_weight", type=float, default=1.0)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--gla_tau", type=float, default=None)
    p.add_argument("--task_schedule", type=str, default="", help="Empty=joint; e.g. seg,bm for GA-MTL")
    p.add_argument("--steps_per_epoch", type=int, default=None)
    p.add_argument("--use_amp", action="store_true")

    # Legacy/simple paths (single train dir)
    p.add_argument("--image-dir", type=Path, default=None)
    p.add_argument("--mask-dir", type=Path, default=None)
    p.add_argument("--label-file", type=Path, default=None)
    p.add_argument("--epochs", type=int, default=None, help="alias for --epoch")
    p.add_argument("--output", type=Path, default=None, help="alias for dir_checkpoint root")
    p.add_argument("--device", type=str, default=None)

    args = p.parse_args()
    args.use_dilation = str(args.use_dilation).lower() in ("true", "1", "yes", "y")
    if args.epochs is not None:
        args.epoch = args.epochs
    if args.output is not None:
        args.dir_checkpoint = str(args.output)
    if args.train_image_path is None and args.image_dir is not None:
        args.train_image_path = str(args.image_dir)
        args.train_mask_path = str(args.mask_dir) if args.mask_dir else None
        args.train_label_path = str(args.label_file) if args.label_file else None
    return args


def _save_checkpoint(model, path: Path, args) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict()}, path)


def main() -> None:
    args = parse_args()
    seed_torch(args.seed)

    use_real = bool(args.train_image_path and args.train_mask_path)
    if not use_real:
        print("Missing --train_image_path/--train_mask_path — use full CLI or legacy --image-dir.")
        return

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    save_dir = os.path.join("logs", args.dataset_name, f"{args.method}_{timestamp}")
    os.makedirs(save_dir, exist_ok=True)
    log_path = os.path.join(save_dir, f"{args.method}_{args.dataset_name}_log.log")
    log_file = open(log_path, "w", encoding="utf-8")

    if torch.cuda.is_available():
        device = torch.device(f"cuda:{args.cuda_device}")
    elif args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cpu")

    try:
        log_print(f"Training started at {time.ctime()}\n", log_file)
        log_print(f"device={device}\n", log_file)

        dataset = ThyroidMultitaskDataset(
            args.train_image_path,
            args.train_mask_path,
            args.train_label_path,
            img_size=args.img_size,
            mode="train",
        )
        dataloader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            drop_last=True,
            pin_memory=device.type == "cuda",
        )

        p_benign, p_malignant, gla_tau = gla_params_malignancy(
            args.train_label_path, gla_tau=args.gla_tau, log_file=log_file
        )

        mt_kw = build_multitask_init_kwargs(
            img_size=args.img_size,
            embed_dim=args.embed_dim,
            use_dilation=args.use_dilation,
            attention_block=args.attention_block,
            channel_attention=args.channel_attention,
        )
        model = MambaNA_UNet_MULTITASK(**mt_kw).to(device)

        if args.pretrained_encoder:
            info = load_mamba_sr_encoder(model.encoder, args.pretrained_encoder)
            log_print(f"Pretrained encoder: {info}\n", log_file)

        optimizer = opt.AdamW(
            [{"params": model.parameters(), "initial_lr": args.lr}],
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
        scheduler = CosineAnnealingLR(optimizer, args.epoch, eta_min=1e-7)
        writer = tensorboardX.SummaryWriter(os.path.join(save_dir, "tensorboard_logs"))
        scaler = torch.cuda.amp.GradScaler(enabled=bool(args.use_amp))

        schedule = [t.strip() for t in args.task_schedule.split(",") if t.strip()]
        use_gamtl = len(schedule) > 0
        if use_gamtl:
            for t in schedule:
                if t not in ("seg", "bm"):
                    raise ValueError(f"Unsupported task in schedule: {t} (TI-RADS not enabled)")
            steps_per_epoch = (
                args.steps_per_epoch
                if args.steps_per_epoch is not None
                else max(1, len(dataloader) // len(schedule))
            )
            log_print(f"GA-MTL schedule={schedule}, steps_per_epoch={steps_per_epoch}\n", log_file)
        else:
            log_print("Optimization: joint seg+bm per batch\n", log_file)

        test_names = args.test_dataset_names or []
        test_img = args.test_image_paths or []
        test_mask = args.test_mask_paths or []
        test_labels = args.test_label_paths or [None] * len(test_names)
        if test_labels and len(test_labels) < len(test_names):
            test_labels = list(test_labels) + [None] * (len(test_names) - len(test_labels))

        epoch_dice: dict[str, list[float]] = {n: [] for n in test_names}
        epoch_auroc: dict[str, list[float]] = {n: [] for n in test_names}
        best_score = -1.0
        best_ckpt_path: Path | None = None
        ckpt_dir = Path(args.dir_checkpoint) / args.dataset_name / timestamp

        it = _reset_iter(dataloader)
        global_step = 0

        for epoch in range(args.epoch):
            model.train()
            seg_sum = bm_sum = 0.0
            n_seg = n_bm = 0

            if use_gamtl:
                for _step in range(steps_per_epoch):
                    optimizer.zero_grad(set_to_none=True)
                    for task_name in schedule:
                        batch, it = _next_batch(it, dataloader)
                        x = batch["image"].to(device, non_blocking=True)
                        with torch.cuda.amp.autocast(enabled=bool(args.use_amp)):
                            pred_seg, pred_bm, _ = model(x)
                            if task_name == "seg":
                                target = batch["label"].to(device, non_blocking=True)
                                loss = args.seg_weight * structure_loss(pred_seg, target)
                                seg_sum += float(loss.detach().item())
                                n_seg += 1
                            else:
                                loss = args.bm_weight * _bm_loss_on_batch(
                                    pred_bm, batch["malignancy"], device, p_benign, p_malignant, gla_tau
                                )
                                bm_sum += float(loss.detach().item())
                                n_bm += 1
                            loss = loss / float(len(schedule))
                        scaler.scale(loss).backward()
                    if args.grad_clip > 0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                    global_step += 1
            else:
                for batch in dataloader:
                    x = batch["image"].to(device, non_blocking=True)
                    target = batch["label"].to(device, non_blocking=True)
                    optimizer.zero_grad(set_to_none=True)
                    with torch.cuda.amp.autocast(enabled=bool(args.use_amp)):
                        pred_seg, pred_bm, _ = model(x)
                        loss_seg = args.seg_weight * structure_loss(pred_seg, target)
                        loss_bm = args.bm_weight * _bm_loss_on_batch(
                            pred_bm, batch["malignancy"], device, p_benign, p_malignant, gla_tau
                        )
                        loss = loss_seg + loss_bm
                    scaler.scale(loss).backward()
                    if args.grad_clip > 0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                    seg_sum += float(loss_seg.detach().item())
                    bm_sum += float(loss_bm.detach().item())
                    n_seg += 1
                    n_bm += 1
                    global_step += 1

            scheduler.step()
            log_print(
                f"Epoch {epoch + 1}/{args.epoch}: seg_loss={seg_sum / max(1, n_seg):.4f}, "
                f"bm_loss={bm_sum / max(1, n_bm):.4f}\n",
                log_file,
            )

            if (epoch + 1) % args.checkpoint_interval == 0 or epoch == args.epoch - 1:
                ckpt = ckpt_dir / f"{args.method}_{args.dataset_name}_epoch_{epoch + 1}.pth"
                _save_checkpoint(model, ckpt, args)
                log_print(f"Saved {ckpt}\n", log_file)

            if test_names and (epoch + 1) % args.eval_interval == 0:
                log_print(f"\nEval epoch {epoch + 1}\n", log_file)
                model.eval()
                mean_dice_all = []
                mean_auroc_all = []
                with torch.no_grad():
                    for name, img_p, mask_p, lab_p in zip(test_names, test_img, test_mask, test_labels):
                        test_ds = ThyroidMultitaskDataset(img_p, mask_p, lab_p, args.img_size, mode="test")
                        test_loader = DataLoader(
                            test_ds,
                            batch_size=args.batch_size,
                            shuffle=False,
                            num_workers=args.num_workers,
                        )
                        results = evaluate_model(model, test_loader, device, threshold=0.5)
                        dice, hd95, bm_m = _new_metrics_to_legacy(results)
                        auroc = bm_m.get("auroc", 0.0)
                        epoch_dice[name].append(dice)
                        epoch_auroc[name].append(auroc)
                        mean_dice_all.append(dice)
                        mean_auroc_all.append(auroc)
                        log_print(
                            f"  {name}: Dice={dice:.4f}, HD95={hd95:.4f}, "
                            f"BM AUROC={auroc:.4f}, F1={bm_m.get('f1_score', 0.0):.4f}\n",
                            log_file,
                        )

                score = float(np.mean(mean_dice_all)) if mean_dice_all else 0.0
                if score > best_score:
                    best_score = score
                    best_ckpt_path = ckpt_dir / f"{args.method}_{args.dataset_name}_best_dice.pth"
                    _save_checkpoint(model, best_ckpt_path, args)
                    log_print(f"New best mean Dice={score:.4f} -> {best_ckpt_path}\n", log_file)

        last_ckpt = ckpt_dir / f"{args.method}_{args.dataset_name}_last.pth"
        _save_checkpoint(model, last_ckpt, args)
        log_print(f"Training done. last={last_ckpt}\n", log_file)
        writer.close()

        export_src = best_ckpt_path if best_ckpt_path and best_ckpt_path.is_file() else last_ckpt
        if args.export is not None:
            args.export.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(export_src, args.export)
            log_print(f"Exported {export_src} -> {args.export}\n", log_file)

    except Exception:
        import traceback

        log_print(traceback.format_exc() + "\n", log_file)
        raise
    finally:
        log_file.close()


if __name__ == "__main__":
    main()