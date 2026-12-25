#!/usr/bin/env bash
set -euo pipefail

# MambaNASegCls inference smoke test (seg + BM cls, no ThyroidCascadeAgent).
# Activate conda env mamba_thyroid before running.

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
IMAGE_PATH="/mnt/wangbd8/workspace/DataSets/ThyroidAgent/train_val_test/sample/images/0001.jpg"
CHECKPOINT="/mnt/wangbd8/workspace/Mamba_Thyroid_Agent/MambaNAThyroidTrain/MambaNASegCls/output/checkpoints/gamtl_train_multitask_sample/20261221_203930/mambana_multitask_gamtl_train_multitask_sample_best_dice.pth"
OUT_DIR="/mnt/wangbd8/workspace/Mamba_Thyroid_Agent/MambaNAThyroidTrain/MambaNASegCls/output/infer_sample"

if [[ ! -f "$IMAGE_PATH" ]]; then
  echo "image not found: $IMAGE_PATH" >&2
  exit 1
fi
if [[ ! -f "$CHECKPOINT" ]]; then
  echo "checkpoint not found: $CHECKPOINT" >&2
  exit 1
fi

ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT/MambaNAThyroid"

export CUDA_VISIBLE_DEVICES
python scripts/run_infer.py \
  --image "$IMAGE_PATH" \
  --checkpoint "$CHECKPOINT" \
  --device cuda \
  --out-dir "$OUT_DIR"

echo "mask: $OUT_DIR/mask.png"
echo "cls:  $OUT_DIR/cls.json"
