#!/usr/bin/env python3
"""AutoGluon BM infer: image + mask → radiomics → TabularPredictor (no cascade)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PYR_ROOT = Path(__file__).resolve().parents[1]
if str(PYR_ROOT) not in sys.path:
    sys.path.insert(0, str(PYR_ROOT))

from binary_class.extract_base_radiomics import _extract_one  # noqa: E402
from binary_class.new_code.feature_presets import resolve_radiomics_params  # noqa: E402

META_COLS = ("filename", "image_path", "mask_path")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Single-image AutoGluon radiomics inference.")
    p.add_argument("--image", required=True, help="ultrasound image path")
    p.add_argument("--mask", required=True, help="ROI mask path, same stem as image")
    p.add_argument("--model_dir", required=True, help="AutoGluon TabularPredictor directory")
    p.add_argument("--out_dir", type=Path, default=Path("output/infer_one"))
    p.add_argument("--radiomics_params", default=None, help="pyradiomics YAML; default radiomics_2d.yaml")
    p.add_argument("--mask_threshold", type=int, default=0)
    p.add_argument("--spacing_x", type=float, default=1.0)
    p.add_argument("--spacing_y", type=float, default=1.0)
    return p.parse_args()


def _align_features(features: dict, predictor) -> pd.DataFrame:
    row = {k: v for k, v in features.items() if k not in META_COLS}
    df = pd.DataFrame([row])
    try:
        feature_names = list(predictor.feature_metadata_in.get_features())
    except Exception:
        feature_names = None
    if feature_names:
        for col in feature_names:
            if col not in df.columns:
                df[col] = 0.0
        df = df.reindex(columns=feature_names, fill_value=0.0)
    return df


def _binary_predictions(predictor, proba_row) -> tuple[dict[str, float], str, float]:
    class_labels = list(predictor.class_labels)
    malignant_label = None
    for cl in class_labels:
        if str(cl).lower() in ("1", "malignant", "m"):
            malignant_label = cl
            break
    if malignant_label is None:
        malignant_label = class_labels[-1]
    p_mal = float(proba_row[malignant_label])
    predictions = {"良性": 1.0 - p_mal, "恶性": p_mal}
    top_class = max(predictions, key=predictions.get)
    return predictions, top_class, predictions[top_class]


def main() -> None:
    args = parse_args()
    image_path = Path(args.image)
    mask_path = Path(args.mask)
    model_dir = Path(args.model_dir)

    if not image_path.is_file():
        raise FileNotFoundError(f"image not found: {image_path}")
    if not mask_path.is_file():
        raise FileNotFoundError(f"mask not found: {mask_path}")
    predictor_pkl = model_dir / "predictor.pkl"
    if not predictor_pkl.is_file():
        raise FileNotFoundError(
            f"AutoGluon model not found: {predictor_pkl}\n"
            "Train first with: bash scripts/run_bm_dataset3_gtmask.sh"
        )

    from autogluon.tabular import TabularPredictor
    from radiomics import featureextractor

    params_path = resolve_radiomics_params("full", args.radiomics_params)
    extractor = featureextractor.RadiomicsFeatureExtractor(str(params_path))
    features = _extract_one(
        extractor=extractor,
        image_path=str(image_path),
        mask_path=str(mask_path),
        filename=image_path.name,
        mask_threshold=args.mask_threshold,
        spacing=(args.spacing_x, args.spacing_y),
    )

    predictor = TabularPredictor.load(str(model_dir), require_py_version_match=False)
    df = _align_features(features, predictor)
    proba = predictor.predict_proba(df, as_pandas=True, as_multiclass=True)
    predictions, top_class, top_confidence = _binary_predictions(predictor, proba.iloc[0])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cls_path = args.out_dir / "cls.json"
    payload = {
        "filename": image_path.name,
        "top_class": top_class,
        "top_confidence": top_confidence,
        "predictions": predictions,
        "model_dir": str(model_dir),
    }
    with open(cls_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"wrote {args.out_dir}")
    print(f"cls:  {cls_path}")
    print(f"{top_class}  {top_confidence:.4f}")


if __name__ == "__main__":
    main()
