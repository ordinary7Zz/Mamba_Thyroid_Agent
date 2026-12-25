#!/usr/bin/env bash
set -euo pipefail

# AutoGluon BM inference smoke test (image + GT mask, no ThyroidCascadeAgent).
# Activate conda env mamba_thyroid before running.

IMAGE_PATH="/mnt/wangbd8/workspace/DataSets/ThyroidAgent/train_val_test/sample/images/0001.jpg"
MASK_PATH="/mnt/wangbd8/workspace/DataSets/ThyroidAgent/train_val_test/sample/masks/0001.jpg"
MODEL_DIR="/mnt/wangbd8/workspace/ThyroidAgent/dino_unet_multitask/pyradiomics_train/autogluon_model/gt"
OUT_DIR="/mnt/wangbd8/workspace/Mamba_Thyroid_Agent/MambaNAThyroidTrain/pyradiomics_autogluon/output/infer_sample"

if [[ ! -f "$IMAGE_PATH" ]]; then
  echo "image not found: $IMAGE_PATH" >&2
  exit 1
fi
if [[ ! -f "$MASK_PATH" ]]; then
  echo "mask not found: $MASK_PATH" >&2
  exit 1
fi
if [[ ! -f "$MODEL_DIR/predictor.pkl" ]]; then
  echo "model not found: $MODEL_DIR/predictor.pkl" >&2
  exit 1
fi

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
python scripts/infer_autogluon.py \
  --image "$IMAGE_PATH" \
  --mask "$MASK_PATH" \
  --model_dir "$MODEL_DIR" \
  --out_dir "$OUT_DIR" \
  --radiomics_params "$ROOT/radiomics_2d.yaml"

echo "cls:  $OUT_DIR/cls.json"
