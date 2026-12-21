"""
Optional bridge into ThyroidCascadeAgent factories.

All Mamba architecture code lives under mambathyroid/; this module only wraps experts
into Thyroid's BaseSegmentationModel / BaseClassificationModel when you run the cascade.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from mambathyroid.inference.cls_expert import MambaThyroidClassificationExpert
from mambathyroid.inference.seg_expert import MambaThyroidSegmentationExpert


def _thyroid_seg_base():
    from segmentation.base_model import BaseSegmentationModel, SegModelOutput

    return BaseSegmentationModel, SegModelOutput


def _thyroid_cls_base():
    from classification.base_model import BaseClassificationModel, ClsModelOutput

    return BaseClassificationModel, ClsModelOutput


def build_seg_adapter_class():
    BaseSegmentationModel, SegModelOutput = _thyroid_seg_base()

    class MambaThyroidSegCascadeAdapter(BaseSegmentationModel):
        """Thin delegate to MambaThyroidSegmentationExpert."""

        def __init__(self, model_name: str, model_path: str, device: str = "cuda", **kwargs):
            super().__init__(model_name=model_name, model_path=model_path, device=device, **kwargs)
            self._expert = MambaThyroidSegmentationExpert(
                model_path=model_path,
                input_size=tuple(kwargs.get("input_size", (224, 224))),
                img_size=kwargs.get("img_size"),
                embed_dim=int(kwargs.get("embed_dim", 48)),
                use_dilation=bool(kwargs.get("use_dilation", False)),
                threshold=float(kwargs.get("threshold", 0.5)),
                mamba_normalize=bool(kwargs.get("mamba_normalize", True)),
                device=device,
            )

        def load_model(self) -> None:
            self._expert.load()
            self.is_loaded = True

        def unload_model(self) -> None:
            self._expert.model = None
            self.is_loaded = False
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        def predict(self, image: np.ndarray) -> SegModelOutput:
            pred = self._expert.predict(image, model_name=self.model_name)
            return SegModelOutput(
                model_name=pred.model_name,
                mask=pred.mask,
                confidence_map=pred.confidence_map,
                metadata={**self.get_metadata(), **pred.metadata},
            )

    return MambaThyroidSegCascadeAdapter


def build_cls_adapter_class():
    BaseClassificationModel, ClsModelOutput = _thyroid_cls_base()

    class MambaThyroidClsCascadeAdapter(BaseClassificationModel):
        def __init__(self, model_name: str, model_path: str, device: str = "cuda", **kwargs):
            super().__init__(
                model_name=model_name,
                model_path=model_path,
                use_tirads=bool(kwargs.get("use_tirads", False)),
                device=device,
                **kwargs,
            )
            self._expert = MambaThyroidClassificationExpert(
                model_path=model_path,
                use_tirads=self.use_tirads,
                input_size=tuple(kwargs.get("input_size", (224, 224))),
                img_size=kwargs.get("img_size"),
                embed_dim=int(kwargs.get("embed_dim", 48)),
                use_dilation=bool(kwargs.get("use_dilation", False)),
                mamba_normalize=bool(kwargs.get("mamba_normalize", True)),
                device=device,
            )

        @property
        def requires_mask(self) -> bool:
            return False

        def load_model(self) -> None:
            self._expert.load()
            self.is_loaded = True

        def unload_model(self) -> None:
            self._expert.model = None
            self.is_loaded = False
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        def predict(self, image: np.ndarray, mask: Optional[np.ndarray] = None) -> ClsModelOutput:
            pred = self._expert.predict(image, model_name=self.model_name)
            return ClsModelOutput(
                model_name=pred.model_name,
                predictions=pred.predictions,
                top_class=pred.top_class,
                top_confidence=pred.top_confidence,
                requires_mask=False,
                metadata={**self.get_info(), **pred.metadata},
            )

    return MambaThyroidClsCascadeAdapter


def register_thyroid_cascade_models(
    *,
    seg_type: str = "mambana_unet",
    cls_type: str = "mambana_unet_multitask",
) -> None:
    """
    Register MambaThyroid experts into ThyroidCascadeAgent seg/cls factories.
    Call once before run_pipeline (see scripts/run_cascade.py).
    """
    from segmentation.model_factory import SEG_MODEL_REGISTRY
    from classification.model_factory import CLS_MODEL_REGISTRY

    if seg_type not in SEG_MODEL_REGISTRY:
        SEG_MODEL_REGISTRY[seg_type] = build_seg_adapter_class()
    if cls_type not in CLS_MODEL_REGISTRY:
        CLS_MODEL_REGISTRY[cls_type] = build_cls_adapter_class()