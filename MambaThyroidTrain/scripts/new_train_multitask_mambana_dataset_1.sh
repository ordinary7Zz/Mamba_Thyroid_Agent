#!/usr/bin/env bash
set -euo pipefail

# Reference: ThyroidAgent/.../new_train_multitask_gamtl_dataset_1.sh
# Run from MambaThyroidTrain/ with: pip install -e ../MambaThyroid

Train_DATASET="dataset_1"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
METHOD="mambana_multitask"

TRAIN_IMAGE_PATH="/mnt/wangbd8/workspace/DataSets/ThyroidAgent/train_val_test/Superimposed_multitask/${Train_DATASET}/train/images/"
TRAIN_MASK_PATH="/mnt/wangbd8/workspace/DataSets/ThyroidAgent/train_val_test/Superimposed_multitask/${Train_DATASET}/train/masks/"
TRAIN_LABEL_PATH="/mnt/wangbd8/workspace/DataSets/ThyroidAgent/train_val_test/Superimposed_multitask/${Train_DATASET}/train/${Train_DATASET}_train_label.json"

EPOCH=50
LR=1e-4
BATCH_SIZE=12
CHECKPOINT_DIR="/mnt/wangbd8/workspace/Mamba_Thyroid_Agent/MambaThyroidTrain/output/checkpoints"
CHECKPOINT_INTERVAL=10
EVAL_INTERVAL=10
DATASET_NAME="gamtl_train_multitask_${Train_DATASET}"

# Optional: mamba_sr encoder (edit path)
# PRETRAINED_ENCODER="/path/to/mamba_sr/experiments/.../models/net_g_xxxx.pth"
PRETRAINED_ENCODER=""

EXPORT_PATH="/mnt/wangbd8/workspace/Mamba_Thyroid_Agent/data/MambaThyroid/weights/all_datasets/mambana_multitask.pth"

TEST_DATASET_NAMES=(
  "TN3K"
  "ThyroidXL"
  "PKTN"
  "TN5K"
  "DDTI"
  "Zhujiang2K"
)

TEST_IMAGE_PATHS=(
  "/mnt/wangbd8/workspace/DataSets/ThyroidAgent/train_val_test/TN3K/test/images/"
  "/mnt/wangbd8/workspace/DataSets/ThyroidAgent/train_val_test/ThyroidXL/test/images/"
  "/mnt/wangbd8/workspace/DataSets/ThyroidAgent/train_val_test/PKTN/test/images/"
  "/mnt/wangbd8/workspace/DataSets/ThyroidAgent/train_val_test/TN5K/test/images/"
  "/mnt/wangbd8/workspace/DataSets/ThyroidAgent/train_val_test/DDTI_Classification/all/images_processed/"
  "/mnt/wangbd8/workspace/DataSets/ThyroidAgent/train_val_test/finall_data/image/"
)

TEST_MASK_PATHS=(
  "/mnt/wangbd8/workspace/DataSets/ThyroidAgent/train_val_test/TN3K/test/masks/"
  "/mnt/wangbd8/workspace/DataSets/ThyroidAgent/train_val_test/ThyroidXL/test/masks/"
  "/mnt/wangbd8/workspace/DataSets/ThyroidAgent/train_val_test/PKTN/test/masks/"
  "/mnt/wangbd8/workspace/DataSets/ThyroidAgent/train_val_test/TN5K/test/masks/"
  "/mnt/wangbd8/workspace/DataSets/ThyroidAgent/train_val_test/DDTI_Classification/all/images_processed/"
  "/mnt/wangbd8/workspace/DataSets/ThyroidAgent/train_val_test/finall_data/mask/"
)

TEST_LABEL_PATHS=(
  "/mnt/wangbd8/workspace/DataSets/ThyroidAgent/train_val_test/TN3K/test/TN3K_test_label.json"
  "/mnt/wangbd8/workspace/DataSets/ThyroidAgent/train_val_test/ThyroidXL/test/ThyroidXL_test_label.json"
  "/mnt/wangbd8/workspace/DataSets/ThyroidAgent/train_val_test/PKTN/test/PKTN_test_label.json"
  "/mnt/wangbd8/workspace/DataSets/ThyroidAgent/train_val_test/TN5K/test/TN5K_test_label.json"
  "/mnt/wangbd8/workspace/DataSets/ThyroidAgent/train_val_test/DDTI_Classification/all/DDTI_Classification_test_label.json"
  "/mnt/wangbd8/workspace/DataSets/ThyroidAgent/train_val_test/finall_data/data_label.json"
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
  --export "$EXPORT_PATH"
)

if [[ -n "$PRETRAINED_ENCODER" ]]; then
  CMD+=(--pretrained_encoder "$PRETRAINED_ENCODER")
fi

# GA-MTL (DINO default): uncomment next line
# CMD+=(--task_schedule "seg,bm")

"${CMD[@]}"