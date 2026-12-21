#!/usr/bin/env python3
"""Standalone infer: one image → seg mask + cls (no ThyroidCascadeAgent)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "MambaNA"))

from mambathyroid.inference import (  # noqa: E402
    MambaThyroidClassificationExpert,
    MambaThyroidSegmentationExpert,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="RGB image path")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out-dir", type=Path, default=Path("output/infer_one"))
    args = parser.parse_args()

    image = cv2.cvtColor(cv2.imread(str(args.image)), cv2.COLOR_BGR2RGB)
    seg = MambaThyroidSegmentationExpert(args.checkpoint, device=args.device)
    cls = MambaThyroidClassificationExpert(args.checkpoint, device=args.device)
    seg.load()
    cls.load()
    seg_pred = seg.predict(image)
    cls_pred = cls.predict(image)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out_dir / "mask.png"), (seg_pred.mask * 255).astype(np.uint8))
    with open(args.out_dir / "cls.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "top_class": cls_pred.top_class,
                "top_confidence": cls_pred.top_confidence,
                "predictions": cls_pred.predictions,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"wrote {args.out_dir}")


if __name__ == "__main__":
    main()