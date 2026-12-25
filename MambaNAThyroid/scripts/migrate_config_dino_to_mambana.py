#!/usr/bin/env python3
"""One-off: replace dinov3_unet* with mambana_* in config YAML under MambaNAThyroid/config."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "config"

SEG_PATH_RE = re.compile(
    r"^(?P<indent>\s*)model_path:\s*(?P<q>\"?)"
    r"(?P<old>.*/(?:Segmentation_Agent/weights|infer_dinov3_unet)[^\"\n]*)"
    r"(?P=q)\s*$",
    re.MULTILINE,
)
CLS_PATH_RE = re.compile(
    r"^(?P<indent>\s*)model_path:\s*(?P<q>\"?)"
    r"(?P<old>.*/(?:Classification_Agent/weights|infer_dinov3_unet_multitask)[^\"\n]*)"
    r"(?P=q)\s*$",
    re.MULTILINE,
)
COHORT_RE = re.compile(r"/weights/([^/]+)/")


def cohort_from_path(old: str) -> str:
    m = COHORT_RE.search(old.replace("infer_dinov3", "weights"))
    if m:
        return m.group(1)
    if "dataset_4" in old or "all_datasets" in old:
        return "all_datasets"
    return "all_datasets"


def new_weight_path(cohort: str) -> str:
    return f"../data/MambaNAThyroid/weights/{cohort}/mambana_multitask.pth"


def transform(text: str) -> str:
    text = text.replace('type: "dinov3_unet"', 'type: "mambana_unet"')
    text = text.replace("type: dinov3_unet\n", "type: mambana_unet\n")
    text = text.replace('type: "dinov3_unet_multitask"', 'type: "mambana_unet_multitask"')
    text = text.replace("type: dinov3_unet_multitask\n", "type: mambana_unet_multitask\n")

    def seg_repl(m: re.Match) -> str:
        cohort = cohort_from_path(m.group("old"))
        q = m.group("q") or ""
        return f'{m.group("indent")}model_path: {q}{new_weight_path(cohort)}{q}'

    def cls_repl(m: re.Match) -> str:
        cohort = cohort_from_path(m.group("old"))
        q = m.group("q") or ""
        return f'{m.group("indent")}model_path: {q}{new_weight_path(cohort)}{q}'

    text = SEG_PATH_RE.sub(seg_repl, text)
    text = CLS_PATH_RE.sub(cls_repl, text)
    return text


def main() -> None:
    count = 0
    for path in sorted(ROOT.rglob("*.yaml")):
        original = path.read_text(encoding="utf-8")
        if "dinov3_unet" not in original:
            continue
        updated = transform(original)
        if updated != original:
            path.write_text(updated, encoding="utf-8")
            count += 1
            print(path.relative_to(ROOT.parent))
    print(f"updated {count} files")


if __name__ == "__main__":
    main()