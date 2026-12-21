"""Multi-task dataset (DINO MultiTaskDataset layout, Mamba [0,1] preprocess)."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Optional

import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode


class ThyroidMultitaskDataset(Dataset):
    """
    Flat image/mask dirs + label JSON (list of dicts with filename, malignancy).
    Returns: image [3,H,W] in [0,1], label mask [1,H,W], malignancy scalar (int, -1 if missing).
    """

    def __init__(
        self,
        image_root: str | Path,
        gt_root: str | Path,
        label_json_path: str | Path | None,
        img_size: int = 224,
        mode: str = "train",
    ) -> None:
        self.image_root = str(image_root).rstrip("/") + "/"
        self.gt_root = str(gt_root).rstrip("/") + "/"
        self.label_json_path = label_json_path
        self.img_size = img_size
        self.mode = mode

        self.label_data = self._load_label_data(label_json_path)
        self.images = self._list_image_files(self.image_root)
        self.gts = self._list_image_files(self.gt_root)
        if len(self.images) != len(self.gts):
            raise ValueError(
                f"Image/mask count mismatch: {len(self.images)} vs {len(self.gts)} "
                f"({self.image_root}, {self.gt_root})"
            )
        self.label_mapping = self._build_label_mapping(self.label_data)

    @staticmethod
    def _load_label_data(label_json_path: str | Path | None) -> list[dict]:
        if not label_json_path:
            return []
        with open(label_json_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if isinstance(raw, dict):
            return list(raw.values())
        return raw

    @staticmethod
    def _list_image_files(root: str) -> list[str]:
        suffixes = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
        return sorted(
            os.path.join(root, name)
            for name in os.listdir(root)
            if name.lower().endswith(suffixes)
        )

    @staticmethod
    def _normalize_rel(path: str) -> str:
        return os.path.normpath(path.replace("\\", "/"))

    def _build_label_mapping(self, label_data: list[dict]) -> dict[str, dict]:
        mapping: dict[str, dict] = {}
        for item in label_data:
            filename = item.get("filename")
            if not filename:
                continue
            normalized = self._normalize_rel(str(filename))
            basename = os.path.basename(normalized)
            labels = {
                "malignancy": int(item.get("malignancy", -1)),
            }
            mapping[normalized] = labels
            mapping[basename] = labels
        return mapping

    def _transform_pair(self, image: Image.Image, mask: Image.Image) -> tuple:
        size = (self.img_size, self.img_size)
        image = TF.resize(image, size, interpolation=InterpolationMode.BILINEAR)
        mask = TF.resize(mask, size, interpolation=InterpolationMode.NEAREST)

        if self.mode == "train":
            if random.random() < 0.5:
                image = TF.hflip(image)
                mask = TF.hflip(mask)
            if random.random() < 0.5:
                image = TF.vflip(image)
                mask = TF.vflip(mask)

        image_t = TF.to_tensor(image)
        mask_t = TF.to_tensor(mask)
        mask_t = (mask_t > 0.5).float()
        return image_t, mask_t

    def __getitem__(self, idx: int) -> dict:
        image_path = self.images[idx]
        mask_path = self.gts[idx]
        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")
        image_t, mask_t = self._transform_pair(image, mask)

        filename = os.path.basename(image_path)
        mal = self.label_mapping.get(filename, {}).get("malignancy", -1)

        return {
            "image": image_t,
            "label": mask_t,
            "malignancy": mal,
            "filename": filename,
        }

    def __len__(self) -> int:
        return len(self.images)