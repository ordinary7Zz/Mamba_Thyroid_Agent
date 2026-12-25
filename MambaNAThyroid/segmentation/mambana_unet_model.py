"""MambaNAThyroid multitask checkpoint — segmentation branch for cascade."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from mambanasegcls.models import MambaNA_UNet_MULTITASK
from mambanasegcls.models.factory_kwargs import build_multitask_init_kwargs

from .base_model import BaseSegmentationModel, SegModelOutput
from .model_factory import register_seg_model


@register_seg_model("mambana_unet")
class MambaNAUnetSegmentationModel(BaseSegmentationModel):
    def __init__(
        self,
        model_name: str,
        model_path: str,
        input_size: tuple[int, int] = (224, 224),
        threshold: float = 0.5,
        mamba_normalize: bool = True,
        use_dilation: bool = False,
        embed_dim: int = 48,
        img_size: int | None = None,
        attention_block: str | None = None,
        channel_attention: str | None = None,
        device: str = "cuda",
        **kwargs,
    ):
        super().__init__(
            model_name=model_name,
            model_path=model_path,
            input_size=input_size,
            threshold=threshold,
            device=device,
            **kwargs,
        )
        self.use_dilation = use_dilation
        self.embed_dim = embed_dim
        self.mamba_img_size = img_size or input_size[0]
        self._multitask_kw = build_multitask_init_kwargs(
            img_size=self.mamba_img_size,
            embed_dim=embed_dim,
            use_dilation=use_dilation,
            attention_block=attention_block,
            channel_attention=channel_attention,
            extra=kwargs,
        )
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

    def load_model(self) -> None:
        print(f"  加载 {self.model_name} (mambana seg) 从 {self.model_path}")
        path = Path(self.model_path)
        if not path.exists():
            raise FileNotFoundError(f"权重文件不存在: {path}")

        self.model = MambaNA_UNet_MULTITASK(**self._multitask_kw)
        checkpoint = torch.load(path, map_location=self.device)
        state_dict = (
            checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))
            if isinstance(checkpoint, dict)
            else checkpoint
        )
        self.model.load_state_dict(state_dict, strict=False)
        self.model.to(self.device)
        self.model.eval()
        self.is_loaded = True

    def preprocess(self, image: np.ndarray) -> torch.Tensor:
        image = np.asarray(image)
        if image.dtype in (np.float32, np.float64):
            image = (np.clip(image, 0, 1) * 255).astype(np.uint8)
        return self.transform(Image.fromarray(image)).unsqueeze(0).to(self.device)

    def predict(self, image: np.ndarray) -> SegModelOutput:
        if not self.is_loaded:
            raise RuntimeError("模型未加载，请先调用 load_model()")

        original_shape = image.shape[:2]
        input_tensor = self.preprocess(image)
        with torch.no_grad():
            output = self.model.forward_seg_only(input_tensor)
            prob_map = torch.sigmoid(output).squeeze().cpu().numpy()

        if prob_map.shape != original_shape:
            prob_map_resized = cv2.resize(
                prob_map,
                (original_shape[1], original_shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )
        else:
            prob_map_resized = prob_map

        mask = self._postprocess(prob_map_resized.copy(), original_shape, self.threshold)
        return SegModelOutput(
            model_name=self.model_name,
            mask=mask,
            confidence_map=prob_map_resized,
            metadata=self.get_metadata(),
        )

    def _postprocess(self, prob_map: np.ndarray, original_shape: tuple, threshold: float) -> np.ndarray:
        while prob_map.ndim > 2:
            prob_map = prob_map.squeeze(0)
        mask = (prob_map > threshold).astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        cleaned = np.zeros_like(mask)
        for i in range(1, num_labels):
            if stats[i, cv2.CC_STAT_AREA] >= 50:
                cleaned[labels == i] = 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        return cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)