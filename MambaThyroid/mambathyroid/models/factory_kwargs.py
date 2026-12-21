"""Map YAML / cascade model cfg → MambaNA_UNet_MULTITASK constructor kwargs."""

from __future__ import annotations

from typing import Any

# Passed to MambaNAEncoder inside MambaNA_UNet_MULTITASK (see encoder.py __init__).
ENCODER_OPTION_KEYS = frozenset({
    "patch_size",
    "in_chans",
    "d_state",
    "depths",
    "num_heads",
    "window_size",
    "inner_rank",
    "num_tokens",
    "convffn_kernel_size",
    "mlp_ratio",
    "qkv_bias",
    "img_range",
    "use_checkpoint",
    "attention_block",
    "channel_attention",
    "resi_connection",
})


def _norm_optional_str(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str) and value.strip().lower() in ("", "none", "null"):
        return None
    return value


def build_multitask_init_kwargs(
    *,
    img_size: int,
    embed_dim: int = 48,
    use_dilation: bool = False,
    attention_block: str | None = None,
    channel_attention: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Build kwargs for MambaNA_UNet_MULTITASK.

    attention_block: None | 'Swin' | 'NAT2D'  (NAT2D needs natten)
    channel_attention: None | 'MSCA'
    """
    kw: dict[str, Any] = {
        "img_size": img_size,
        "embed_dim": embed_dim,
        "use_dilation": use_dilation,
        "attention_block": _norm_optional_str(attention_block),
        "channel_attention": _norm_optional_str(channel_attention),
    }
    if extra:
        for key, val in extra.items():
            if key in ENCODER_OPTION_KEYS:
                if key in ("attention_block", "channel_attention"):
                    kw[key] = _norm_optional_str(val)
                else:
                    kw[key] = val
    return kw