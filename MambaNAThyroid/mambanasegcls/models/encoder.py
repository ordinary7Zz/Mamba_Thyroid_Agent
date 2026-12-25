"""MambaNA encoder with per-ASSB stage outputs (for scheme B cls fusion)."""

from __future__ import annotations

import torch
import torch.nn as nn

from mambanasegcls.backbone import ASSB, PatchEmbed, PatchUnEmbed, window_partition
from mambanasegcls.backbone.arch_util import trunc_normal_


class MambaNAEncoder(nn.Module):
    """
    Shallow conv + patch tokenization + stacked ASSB (no SR head).
    Returns last map for segmentation and a list of spatial maps per stage for classification.
    """

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 1,
        in_chans: int = 3,
        embed_dim: int = 48,
        d_state: int = 8,
        depths: tuple[int, ...] = (6, 6, 6, 6),
        num_heads: tuple[int, ...] = (4, 4, 4, 4),
        window_size: int = 16,
        inner_rank: int = 32,
        num_tokens: int = 64,
        convffn_kernel_size: int = 5,
        mlp_ratio: float = 2.0,
        qkv_bias: bool = True,
        img_range: float = 1.0,
        use_checkpoint: bool = False,
        attention_block: str | None = None,
        channel_attention: str | None = None,
        resi_connection: str = "1conv",
    ):
        super().__init__()
        if len(depths) != len(num_heads):
            raise ValueError("depths and num_heads must have the same length")
        self.img_size = img_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.window_size = window_size
        self.img_range = img_range
        self.num_stages = len(depths)

        if in_chans == 3:
            rgb_mean = (0.4488, 0.4371, 0.4040)
            self.register_buffer("mean", torch.Tensor(rgb_mean).view(1, 3, 1, 1), persistent=False)
        else:
            self.register_buffer("mean", torch.zeros(1, 1, 1, 1), persistent=False)

        self.conv_first = nn.Conv2d(in_chans, embed_dim, 3, 1, 1)
        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=embed_dim,
            embed_dim=embed_dim,
            norm_layer=nn.LayerNorm,
        )
        patches_resolution = self.patch_embed.patches_resolution
        self.patches_resolution = patches_resolution

        self.patch_unembed = PatchUnEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=embed_dim,
            embed_dim=embed_dim,
            norm_layer=nn.LayerNorm,
        )

        relative_position_index_SA = self._calculate_rpi_sa()
        self.register_buffer("relative_position_index_SA", relative_position_index_SA)

        self.layers = nn.ModuleList()
        for i_layer, depth in enumerate(depths):
            self.layers.append(
                ASSB(
                    dim=embed_dim,
                    d_state=d_state,
                    idx=i_layer,
                    input_resolution=(patches_resolution[0], patches_resolution[1]),
                    depth=depth,
                    num_heads=num_heads[i_layer],
                    window_size=window_size,
                    inner_rank=inner_rank,
                    num_tokens=num_tokens,
                    convffn_kernel_size=convffn_kernel_size,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    norm_layer=nn.LayerNorm,
                    downsample=None,
                    use_checkpoint=use_checkpoint,
                    img_size=img_size,
                    patch_size=patch_size,
                    resi_connection=resi_connection,
                    attention_block=attention_block,
                    channel_attention=channel_attention,
                )
            )

        self.norm = nn.LayerNorm(embed_dim)
        if resi_connection == "1conv":
            self.conv_after_body = nn.Conv2d(embed_dim, embed_dim, 3, 1, 1)
        elif resi_connection == "3conv":
            self.conv_after_body = nn.Sequential(
                nn.Conv2d(embed_dim, embed_dim // 4, 3, 1, 1),
                nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(embed_dim // 4, embed_dim // 4, 1, 1, 0),
                nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(embed_dim // 4, embed_dim, 3, 1, 1),
            )
        else:
            raise ValueError(f"Unsupported resi_connection: {resi_connection}")

        self.apply(self._init_weights)

    def _init_weights(self, m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def _calculate_rpi_sa(self) -> torch.Tensor:
        coords_h = torch.arange(self.window_size)
        coords_w = torch.arange(self.window_size)
        coords = torch.stack(torch.meshgrid([coords_h, coords_w], indexing="ij"))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += self.window_size - 1
        relative_coords[:, :, 1] += self.window_size - 1
        relative_coords[:, :, 0] *= 2 * self.window_size - 1
        return relative_coords.sum(-1)

    def _calculate_mask(self, x_size: tuple[int, int]) -> torch.Tensor:
        h, w = x_size
        img_mask = torch.zeros((1, h, w, 1))
        h_slices = (
            slice(0, -self.window_size),
            slice(-self.window_size, -(self.window_size // 2)),
            slice(-(self.window_size // 2), None),
        )
        w_slices = (
            slice(0, -self.window_size),
            slice(-self.window_size, -(self.window_size // 2)),
            slice(-(self.window_size // 2), None),
        )
        cnt = 0
        for hs in h_slices:
            for ws in w_slices:
                img_mask[:, hs, ws, :] = cnt
                cnt += 1
        mask_windows = window_partition(img_mask, self.window_size)
        mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
        return attn_mask

    @staticmethod
    def _pad_reflect(x: torch.Tensor, window_size: int) -> tuple[torch.Tensor, int, int, int, int]:
        h_ori, w_ori = x.size(-2), x.size(-1)
        mod = window_size
        h_pad = ((h_ori + mod - 1) // mod) * mod - h_ori
        w_pad = ((w_ori + mod - 1) // mod) * mod - w_ori
        h, w = h_ori + h_pad, w_ori + w_pad
        x = torch.cat([x, torch.flip(x, [2])], 2)[:, :, :h, :]
        x = torch.cat([x, torch.flip(x, [3])], 3)[:, :, :, :w]
        return x, h_ori, w_ori, h, w

    def _normalize_input(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) * self.img_range

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """
        Args:
            x: (B, 3, H, W) in [0, 1] (MambaNA-style, after ToTensor).

        Returns:
            last_map: (B, embed_dim, H, W) for segmentation decoder (+ residual applied).
            stage_maps: len == num_stages, each (B, embed_dim, H, W) for classification fusion.
        """
        x, h_ori, w_ori, h, w = self._pad_reflect(x, self.window_size)
        x = self._normalize_input(x)

        attn_mask = self._calculate_mask((h, w)).to(x.device)
        params = {"attn_mask": attn_mask, "rpi_sa": self.relative_position_index_SA}

        x_first = self.conv_first(x)
        x_size = (h, w)
        tokens = self.patch_embed(x_first)

        stage_maps: list[torch.Tensor] = []
        for layer in self.layers:
            tokens = layer(tokens, x_size, params)
            stage_maps.append(self.patch_unembed(tokens, x_size))

        tokens = self.norm(tokens)
        body = self.patch_unembed(tokens, x_size)
        last_map = self.conv_after_body(body) + x_first

        if h != h_ori or w != w_ori:
            last_map = last_map[..., :h_ori, :w_ori]
            stage_maps = [m[..., :h_ori, :w_ori] for m in stage_maps]

        return last_map, stage_maps