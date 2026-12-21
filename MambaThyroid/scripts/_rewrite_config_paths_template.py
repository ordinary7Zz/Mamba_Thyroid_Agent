#!/usr/bin/env python3
"""One-off: rewrite config YAML paths to Mamba_Thyroid_Agent relative templates."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config"

# Longer patterns first
ABS_REPLACEMENTS = [
    ("/mnt/wangbd8/workspace/DataSets/ThyroidAgent/", "../data/ThyroidAgent/"),
    ("/mnt/wangbd8/workspace/ThyroidAgent/ThyroidCascadeAgent/", "./"),
    ("/mnt/wangbd8/workspace/ThyroidAgent/dino_unet_multitask/", "../data/dino_unet_multitask/"),
    ("/mnt/wangbd8/workspace/ThyroidAgent/my_Thyroid_Infer/", "../data/my_Thyroid_Infer/"),
    ("/mnt/wangbd8/workspace/ThyroidAgent/", "../data/legacy_ThyroidAgent/"),
    ("/mnt/wangbd8/workspace/envs/", "../envs/"),
]

REL_REPLACEMENTS = [
    ("../Segmentation_Agent/", "../data/Segmentation_Agent/"),
    ("../Classification_Agent/", "../data/Classification_Agent/"),
    ("../my_Thyroid_Infer/", "../data/my_Thyroid_Infer/"),
]


def rewrite(text: str) -> str:
    for old, new in ABS_REPLACEMENTS:
        text = text.replace(old, new)
    for old, new in REL_REPLACEMENTS:
        text = text.replace(old, new)
    return text


def main() -> None:
    changed = 0
    for path in sorted(CONFIG.rglob("*")):
        if path.suffix not in (".yaml", ".yml"):
            continue
        raw = path.read_text(encoding="utf-8")
        new = rewrite(raw)
        if new != raw:
            path.write_text(new, encoding="utf-8")
            changed += 1
    print(f"Updated {changed} config files under {CONFIG}")


if __name__ == "__main__":
    main()