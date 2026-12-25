"""Standalone classification expert (multitask checkpoint, cls heads only)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from mambanasegcls.models import MambaNA_UNet_MULTITASK
from mambanasegcls.inference.types import ClsPrediction

BINARY_CLASS_NAMES = ["良性", "恶性"]
TIRADS_CLASS_NAMES = ["TR1", "TR2", "TR3", "TR4", "TR5"]


class MambaNASegClsClassificationExpert:
    def __init__(
        self,
        model_path: str,
        *,
        use_tirads: bool = False,
        input_size: tuple[int, int] = (224, 224),
        img_size: int | None = None,
        embed_dim: int = 48,
        use_dilation: bool = False,
        mamba_normalize: bool = True,
        device: str = "cuda",
    ):
        self.model_path = model_path
        self.use_tirads = use_tirads
        self.input_size = input_size
        self.mamba_img_size = img_size or input_size[0]
        self.embed_dim = embed_dim
        self.use_dilation = use_dilation
        self.device = device
        self.class_names = TIRADS_CLASS_NAMES if use_tirads else BINARY_CLASS_NAMES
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

    def predict(self, image: np.ndarray, *, model_name: str = "mambanasegcls_cls") -> ClsPrediction:
        if self.model is None:
            raise RuntimeError("call load() first")
        arr = np.asarray(image)
        if arr.dtype in (np.float32, np.float64):
            arr = (np.clip(arr, 0, 1) * 255).astype(np.uint8)
        tensor = self.transform(Image.fromarray(arr)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            _, bm, tirads = self.model(tensor)
        if self.use_tirads:
            probs = torch.softmax(tirads, dim=1)[0].cpu().numpy()
            predictions = {n: float(p) for n, p in zip(self.class_names, probs)}
        else:
            p_mal = float(torch.sigmoid(bm)[0, 0].cpu().item())
            predictions = {"良性": 1.0 - p_mal, "恶性": p_mal}
        top_class = max(predictions, key=predictions.get)
        return ClsPrediction(
            model_name=model_name,
            predictions=predictions,
            top_class=top_class,
            top_confidence=predictions[top_class],
            metadata={"checkpoint": self.model_path},
        )