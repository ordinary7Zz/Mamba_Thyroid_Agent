"""Standalone segmentation expert (scheme B checkpoint, seg branch only)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from mambanasegcls.models import MambaNA_UNet_MULTITASK
from mambanasegcls.inference.types import SegPrediction


class MambaNASegClsSegmentationExpert:
    """Loads multitask weights; runs forward_seg_only + postprocess."""

    def __init__(
        self,
        model_path: str,
        *,
        input_size: tuple[int, int] = (224, 224),
        img_size: int | None = None,
        embed_dim: int = 48,
        use_dilation: bool = False,
        threshold: float = 0.5,
        mamba_normalize: bool = True,
        device: str = "cuda",
    ):
        self.model_path = model_path
        self.input_size = input_size
        self.mamba_img_size = img_size or input_size[0]
        self.embed_dim = embed_dim
        self.use_dilation = use_dilation
        self.threshold = threshold
        self.device = device
        self.model: MambaNA_UNet_MULTITASK | None = None
        if mamba_normalize:
            self.transform = transforms.Compose([
                transforms.Resize(list(input_size)),
                transforms.ToTensor(),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize(list(input_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])

    def load(self) -> None:
        path = Path(self.model_path)
        if not path.is_file():
            raise FileNotFoundError(path)
        self.model = MambaNA_UNet_MULTITASK(
            img_size=self.mamba_img_size,
            embed_dim=self.embed_dim,
            use_dilation=self.use_dilation,
        )
        ckpt = torch.load(path, map_location=self.device)
        state = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt
        self.model.load_state_dict(state, strict=False)
        self.model.to(self.device)
        self.model.eval()

    def _preprocess(self, image: np.ndarray) -> torch.Tensor:
        image = np.asarray(image)
        if image.dtype in (np.float32, np.float64):
            image = (np.clip(image, 0, 1) * 255).astype(np.uint8)
        return self.transform(Image.fromarray(image)).unsqueeze(0).to(self.device)

    @staticmethod
    def _mask_from_prob(prob_map: np.ndarray, original_shape: tuple[int, int], threshold: float) -> np.ndarray:
        while prob_map.ndim > 2:
            prob_map = prob_map.squeeze(0)
        if prob_map.shape != original_shape:
            prob_map = cv2.resize(
                prob_map,
                (original_shape[1], original_shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )
        mask = (prob_map > threshold).astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        cleaned = np.zeros_like(mask)
        for i in range(1, num_labels):
            if stats[i, cv2.CC_STAT_AREA] >= 50:
                cleaned[labels == i] = 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        return cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)

    def predict(self, image: np.ndarray, *, model_name: str = "mambanasegcls_seg") -> SegPrediction:
        if self.model is None:
            raise RuntimeError("call load() first")
        original_shape = image.shape[:2]
        tensor = self._preprocess(image)
        with torch.no_grad():
            logits = self.model.forward_seg_only(tensor)
            prob = torch.sigmoid(logits).squeeze().cpu().numpy()
        prob_full = prob
        if prob.shape != original_shape:
            prob_full = cv2.resize(
                prob,
                (original_shape[1], original_shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )
        mask = self._mask_from_prob(prob, original_shape, self.threshold)
        return SegPrediction(
            model_name=model_name,
            mask=mask,
            confidence_map=prob_full.astype(np.float32),
            metadata={"checkpoint": self.model_path},
        )