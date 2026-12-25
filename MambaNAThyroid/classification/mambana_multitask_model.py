"""MambaNAThyroid scheme-B multitask — classification branch for cascade."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from mambanasegcls.models import MambaNA_UNet_MULTITASK
from mambanasegcls.models.factory_kwargs import build_multitask_init_kwargs

from .base_model import BaseClassificationModel, ClsModelOutput
from .model_factory import register_cls_model

BINARY_CLASS_NAMES = ["良性", "恶性"]
TIRADS_CLASS_NAMES = ["TR1", "TR2", "TR3", "TR4", "TR5"]


@register_cls_model("mambana_unet_multitask")
class MambaNAMultitaskClassificationModel(BaseClassificationModel):
    def __init__(
        self,
        model_name: str,
        model_path: str,
        use_tirads: bool = False,
        mamba_normalize: bool = True,
        use_dilation: bool = False,
        embed_dim: int = 48,
        input_size: tuple[int, int] = (224, 224),
        img_size: int | None = None,
        attention_block: str | None = None,
        channel_attention: str | None = None,
        device: str = "cuda",
        **kwargs,
    ):
        super().__init__(
            model_name=model_name,
            model_path=model_path,
            use_tirads=use_tirads,
            device=device,
            **kwargs,
        )
        self.use_dilation = use_dilation
        self.embed_dim = embed_dim
        self.input_size = input_size
        self.mamba_img_size = img_size or input_size[0]
        self._multitask_kw = build_multitask_init_kwargs(
            img_size=self.mamba_img_size,
            embed_dim=embed_dim,
            use_dilation=use_dilation,
            attention_block=attention_block,
            channel_attention=channel_attention,
            extra=kwargs,
        )
        self.class_names = TIRADS_CLASS_NAMES if use_tirads else BINARY_CLASS_NAMES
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

    @property
    def requires_mask(self) -> bool:
        return False

    def load_model(self) -> None:
        print(f"  加载 {self.model_name} (mambana cls) 从 {self.model_path}")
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

    def predict(self, image: np.ndarray, mask: Optional[np.ndarray] = None) -> ClsModelOutput:
        if not self.is_loaded:
            raise RuntimeError("模型未加载，请先调用 load_model()")
        arr = np.asarray(image)
        if arr.dtype in (np.float32, np.float64):
            arr = (np.clip(arr, 0, 1) * 255).astype(np.uint8)
        tensor = self.transform(Image.fromarray(arr)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            _, benign_malignant, tirads = self.model(tensor)
        if self.use_tirads:
            probs = torch.softmax(tirads, dim=1)[0].cpu().numpy()
            predictions = {n: float(p) for n, p in zip(self.class_names, probs)}
        else:
            p_mal = float(torch.sigmoid(benign_malignant)[0, 0].cpu().item())
            predictions = {"良性": 1.0 - p_mal, "恶性": p_mal}
        top_class = max(predictions, key=predictions.get)
        return ClsModelOutput(
            model_name=self.model_name,
            predictions=predictions,
            top_class=top_class,
            top_confidence=predictions[top_class],
            requires_mask=False,
            metadata=self.get_info(),
        )