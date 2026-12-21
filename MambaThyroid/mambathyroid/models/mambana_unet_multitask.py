"""
Scheme B: last-stage pyramid segmentation decoder + 4-stage classification fusion.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .decoder import DilatedConvBlock, Up
from .encoder import MambaNAEncoder


class MambaNA_UNet_MULTITASK(nn.Module):
    """
    MambaNA encoder + DINO-style synthetic FPN seg decoder + multi-stage cls head.
    Forward: (seg_logits, benign_malignant logit, tirads logits)
    """

    def __init__(
        self,
        img_size: int = 224,
        embed_dim: int = 48,
        use_dilation: bool = False,
        num_cls_stages: int | None = None,
        **encoder_kwargs,
    ):
        super().__init__()
        self.img_size = img_size
        self.use_dilation = use_dilation
        self.embed_dim = embed_dim

        encoder_kwargs.setdefault("img_size", img_size)
        encoder_kwargs.setdefault("embed_dim", embed_dim)
        self.encoder = MambaNAEncoder(**encoder_kwargs)

        stages = num_cls_stages if num_cls_stages is not None else self.encoder.num_stages
        if stages != self.encoder.num_stages:
            raise ValueError("num_cls_stages must match encoder.num_stages")

        dec_channels = 128
        self.reduce1 = nn.Conv2d(embed_dim, dec_channels, 1)
        self.reduce2 = nn.Conv2d(embed_dim, dec_channels, 1)
        self.reduce3 = nn.Conv2d(embed_dim, dec_channels, 1)
        self.reduce4 = nn.Conv2d(embed_dim, dec_channels, 1)

        self.up1 = Up(256, dec_channels)
        self.up2 = Up(256, dec_channels)
        self.up3 = Up(256, dec_channels)
        self.up4 = Up(dec_channels, dec_channels)
        self.seg_head = nn.Conv2d(dec_channels, 1, 1)

        if self.use_dilation:
            self.dilate = DilatedConvBlock(dec_channels, dec_channels)

        c = embed_dim
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.global_max_pool = nn.AdaptiveMaxPool2d((1, 1))
        self.layer_attention = nn.Sequential(
            nn.Linear(c * stages, stages),
            nn.Softmax(dim=1),
        )
        self.feature_attention = nn.Sequential(
            nn.Linear(c, c),
            nn.Sigmoid(),
        )
        classification_feature_dim = c * 2
        self.classification_backbone = nn.Sequential(
            nn.Linear(classification_feature_dim, 512),
            nn.GroupNorm(8, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.GroupNorm(8, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
        )
        self.benign_malignant_head = nn.Linear(256, 1)
        self.tirads_head = nn.Linear(256, 5)

    def forward_segmentation(self, features: torch.Tensor, h: int, w: int) -> torch.Tensor:
        x1 = F.interpolate(self.reduce1(features), size=(h // 4, w // 4), mode="bilinear", align_corners=True)
        x2 = F.interpolate(self.reduce2(features), size=(h // 8, w // 8), mode="bilinear", align_corners=True)
        x3 = F.interpolate(self.reduce3(features), size=(h // 16, w // 16), mode="bilinear", align_corners=True)
        x4 = F.interpolate(self.reduce4(features), size=(h // 32, w // 32), mode="bilinear", align_corners=True)
        if self.use_dilation:
            x4 = self.dilate(x4)
        x = self.up4(x4)
        x = self.up3(x, x3)
        x = self.up2(x, x2)
        x = self.up1(x, x1)
        return F.interpolate(self.seg_head(x), scale_factor=2, mode="bilinear", align_corners=True)

    def forward_classification(self, stage_maps: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        b = stage_maps[0].shape[0]
        all_avg_features = []
        all_max_features = []
        for feat in stage_maps:
            all_avg_features.append(self.global_avg_pool(feat).view(b, -1))
            all_max_features.append(self.global_max_pool(feat).view(b, -1))

        concatenated_avg = torch.cat(all_avg_features, dim=1)
        layer_weights = self.layer_attention(concatenated_avg)

        fused_avg = sum(
            avg * w.unsqueeze(1) for avg, w in zip(all_avg_features, layer_weights.transpose(0, 1))
        )
        fused_max = sum(
            mx * w.unsqueeze(1) for mx, w in zip(all_max_features, layer_weights.transpose(0, 1))
        )

        attention_weights = self.feature_attention(fused_avg)
        attended_avg = fused_avg * attention_weights
        attended_max = fused_max * attention_weights

        cls_features = torch.cat([attended_avg, attended_max], dim=1)
        cls_features = self.classification_backbone(cls_features)
        return self.benign_malignant_head(cls_features), self.tirads_head(cls_features)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if x.shape[1] == 3 and x.max() > 1.0:
            x = x / 255.0
        _, _, h, w = x.shape
        last_map, stage_maps = self.encoder(x)
        seg_out = self.forward_segmentation(last_map, h, w)
        benign_malignant, tirads = self.forward_classification(stage_maps)
        return seg_out, benign_malignant, tirads

    def forward_seg_only(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] == 3 and x.max() > 1.0:
            x = x / 255.0
        _, _, h, w = x.shape
        last_map, _ = self.encoder(x)
        return self.forward_segmentation(last_map, h, w)