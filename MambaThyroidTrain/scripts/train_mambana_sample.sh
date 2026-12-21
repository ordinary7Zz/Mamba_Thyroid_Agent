#!/usr/bin/env bash
set -euo pipefail

# Reference: ThyroidAgent/.../new_train_multitask_gamtl_dataset_1.sh
# Run from MambaThyroidTrain/ with: pip install -e ../MambaThyroid

Train_DATASET="sample"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
METHOD="mambana_multitask"

TRAIN_IMAGE_PATH="/mnt/wangbd8/workspace/DataSets/ThyroidAgent/train_val_test/sample/images"
TRAIN_MASK_PATH="/mnt/wangbd8/workspace/DataSets/ThyroidAgent/train_val_test/sample/masks"
TRAIN_LABEL_PATH="/mnt/wangbd8/workspace/DataSets/ThyroidAgent/train_val_test/sample/sample_test_label.json"

EPOCH=5
LR=1e-4
BATCH_SIZE=4
CHECKPOINT_DIR="./output/checkpoints"
CHECKPOINT_INTERVAL=5
EVAL_INTERVAL=5
DATASET_NAME="gamtl_train_multitask_${Train_DATASET}"

# Optional: mamba_sr encoder (edit path)
# PRETRAINED_ENCODER="/path/to/mamba_sr/experiments/.../models/net_g_xxxx.pth"
PRETRAINED_ENCODER=""

TEST_DATASET_NAMES=(
  "TN3K"
)

TEST_IMAGE_PATHS=(
  "/mnt/wangbd8/workspace/DataSets/ThyroidAgent/train_val_test/sample/images"
)

TEST_MASK_PATHS=(
  "/mnt/wangbd8/workspace/DataSets/ThyroidAgent/train_val_test/sample/masks"
)

TEST_LABEL_PATHS=(
  "/mnt/wangbd8/workspace/DataSets/ThyroidAgent/train_val_test/sample/sample_test_label.json"
)

DATASET_NAMES_ARGS=""
IMAGE_PATHS_ARGS=""
MASK_PATHS_ARGS=""
LABEL_PATHS_ARGS=""
for i in "${!TEST_DATASET_NAMES[@]}"; do
  DATASET_NAMES_ARGS="$DATASET_NAMES_ARGS ${TEST_DATASET_NAMES[$i]}"
  IMAGE_PATHS_ARGS="$IMAGE_PATHS_ARGS ${TEST_IMAGE_PATHS[$i]}"
  MASK_PATHS_ARGS="$MASK_PATHS_ARGS ${TEST_MASK_PATHS[$i]}"
  LABEL_PATHS_ARGS="$LABEL_PATHS_ARGS ${TEST_LABEL_PATHS[$i]}"
done

cd "$(dirname "$0")/.."

CMD=(
  python train_multitask.py
  --cuda_device "$CUDA_VISIBLE_DEVICES"
  --method "$METHOD"
  --train_image_path "$TRAIN_IMAGE_PATH"
  --train_mask_path "$TRAIN_MASK_PATH"
  --train_label_path "$TRAIN_LABEL_PATH"
  --test_image_paths $IMAGE_PATHS_ARGS
  --test_mask_paths $MASK_PATHS_ARGS
  --test_label_paths $LABEL_PATHS_ARGS
  --test_dataset_names $DATASET_NAMES_ARGS
  --epoch "$EPOCH"
  --lr "$LR"
  --batch_size "$BATCH_SIZE"
  --dir_checkpoint "$CHECKPOINT_DIR"
  --checkpoint_interval "$CHECKPOINT_INTERVAL"
  --eval_interval "$EVAL_INTERVAL"
  --dataset_name "$DATASET_NAME"
)

if [[ -n "$PRETRAINED_ENCODER" ]]; then
  CMD+=(--pretrained_encoder "$PRETRAINED_ENCODER")
fi

# GA-MTL (DINO default): uncomment next line
# CMD+=(--task_schedule "seg,bm")

"${CMD[@]}"