#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Lightweight, interpretable KL 0-4 ordinal grade predictor (pure NumPy runtime).

Infers radiographic Kellgren-Lawrence (KL) grade probabilities (KL 0..4,
P(KL>=2), P(KL>=3), P(KL>=4)), expected KL grade, and additive log-odds
feature contributions directly from 20-subregion cartilage morphometrics.

Zero scikit-learn / pandas dependency at inference time.
For research use only — not a medical device and not for clinical diagnosis.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

ROIS: List[str] = [
    "aMFC", "ecMFC", "ccMFC", "icMFC", "pMFC",
    "aLFC", "ecLFC", "ccLFC", "icLFC", "pLFC",
    "aMTC", "eMTC", "pMTC", "iMTC", "cMTC",
    "aLTC", "eLTC", "pLTC", "iLTC", "cLTC",
]
MFC, LFC, MTC, LTC = ROIS[0:5], ROIS[5:10], ROIS[10:15], ROIS[15:20]
FC, TC = ROIS[:10], ROIS[10:]
MEDIAL = MFC + MTC
WB_MEDIAL = ["ecMFC", "ccMFC", "icMFC", "cMTC", "eMTC"]
WB_LATERAL = ["ecLFC", "ccLFC", "icLFC", "cLTC", "eLTC"]

KL_FEATURE_SPECS: List[Tuple[str, str, str]] = [
    ("grad_cMTC_vs_periMTC", "内侧胫骨中央-边缘梯度", "mm"),
    ("grad_ccMFC_vs_periMFC", "内侧股骨中央-边缘梯度", "mm"),
    ("rel_aLFC_Th", "前外侧股骨相对厚度", "ratio"),
    ("rel_ccMFC_Th", "中央内侧股骨相对厚度", "ratio"),
    ("rel_cMTC_Th", "中央内侧胫骨相对厚度", "ratio"),
    ("thick_cv_FC", "股骨厚度空间变异系数", "ratio"),
    ("thick_cv_MFC", "内侧股骨厚度变异系数", "ratio"),
    ("thick_cv_MTC", "内侧胫骨厚度变异系数", "ratio"),
    ("ratio_Th_LM_WB", "承重区外/内厚度比", "ratio"),
    ("ratio_Th_LM_FC", "股骨外/内厚度比", "ratio"),
    ("WB_medial_mean_Th", "内侧承重区平均厚度", "mm"),
    ("WB_medial_min_Th", "内侧承重区最小厚度", "mm"),
    ("WB_medial_mean_FCL", "内侧承重区平均 FCL", "%"),
    ("WB_medial_max_FCL", "内侧承重区最大 FCL", "%"),
    ("FCL_sum_medial", "内侧间室 FCL 总和", "%"),
    ("FCL_n_rois_gt1pct", "FCL > 1% 亚区数", "个"),
    ("ccMFC_Th", "中央内侧股骨厚度 ccMFC", "mm"),
    ("cMTC_Th", "中央内侧胫骨厚度 cMTC", "mm"),
    ("aLFC_Vol", "前外侧股骨体积 aLFC", "mm³"),
    ("pMFC_cAB", "后内侧股骨覆盖面积 pMFC", "mm²"),
]
KL_FEATURE_NAMES: List[str] = [spec[0] for spec in KL_FEATURE_SPECS]
_FEATURE_META: Dict[str, Tuple[str, str]] = {k: (lbl, unit) for k, lbl, unit in KL_FEATURE_SPECS}

KL_GRADE_LABELS: Dict[int, str] = {
    0: "正常（无明显退变特征）",
    1: "可疑 OA（KL-1）",
    2: "轻度 OA（KL-2）",
    3: "中度 OA（KL-3）",
    4: "重度 OA（KL-4）",
}

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "kl_ordinal_v1.json"
_MODEL_CACHE: Dict[str, Dict[str, Any]] = {}


def _clean_float(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        x = float(val)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _arr_valid(vals: Sequence[Optional[float]]) -> np.ndarray:
    return np.asarray([float(v) for v in vals if v is not None and math.isfinite(v)], dtype=np.float64)


def _mean_safe(vals: Sequence[Optional[float]]) -> Optional[float]:
    a = _arr_valid(vals)
    return float(a.mean()) if a.size else None


def _cv_safe(vals: Sequence[Optional[float]]) -> Optional[float]:
    a = _arr_valid(vals)
    if a.size < 2:
        return None
    m = float(a.mean())
    if abs(m) < 1e-9:
        return None
    return float(a.std(ddof=1) / m)


def extract_kl_features(
    regions: Mapping[str, Mapping[str, Optional[float]]],
) -> Dict[str, Optional[float]]:
    """Extract the 20 interpretable KL-prediction features from a 20-ROI metrics dict."""
    def metric(roi: str, key: str) -> Optional[float]:
        return _clean_float((regions.get(roi) or {}).get(key))

    th = lambda r: metric(r, "Mean Thickness")
    fcl = lambda r: metric(r, "FCL")

    fc_th = [th(r) for r in FC]
    mfc_th = [th(r) for r in MFC]
    lfc_th = [th(r) for r in LFC]
    tc_th = [th(r) for r in TC]
    mtc_th = [th(r) for r in MTC]
    wb_med_th = [th(r) for r in WB_MEDIAL]
    wb_lat_th = [th(r) for r in WB_LATERAL]
    wb_med_fcl = [fcl(r) for r in WB_MEDIAL]
    all_fcl = _arr_valid([fcl(r) for r in ROIS])

    fc_mean = _mean_safe(fc_th)
    tc_mean = _mean_safe(tc_th)
    mfc_mean = _mean_safe(mfc_th)
    lfc_mean = _mean_safe(lfc_th)
    wb_med_mean = _mean_safe(wb_med_th)
    wb_lat_mean = _mean_safe(wb_lat_th)
    wb_med_valid = _arr_valid(wb_med_th)
    wb_med_fcl_valid = _arr_valid(wb_med_fcl)
    medial_fcl_valid = _arr_valid([fcl(r) for r in MEDIAL])
    peri_mtc_mean = _mean_safe([th("aMTC"), th("pMTC"), th("iMTC"), th("eMTC")])
    peri_mfc_mean = _mean_safe([th("aMFC"), th("pMFC")])

    def _ratio(num: Optional[float], den: Optional[float]) -> Optional[float]:
        if num is None or den is None or abs(den) < 1e-9:
            return None
        return float(num / den)

    def _diff(a: Optional[float], b: Optional[float]) -> Optional[float]:
        if a is None or b is None:
            return None
        return float(a - b)

    return {
        "grad_cMTC_vs_periMTC": _clean_float(_diff(th("cMTC"), peri_mtc_mean)),
        "grad_ccMFC_vs_periMFC": _clean_float(_diff(th("ccMFC"), peri_mfc_mean)),
        "rel_aLFC_Th": _clean_float(_ratio(th("aLFC"), fc_mean)),
        "rel_ccMFC_Th": _clean_float(_ratio(th("ccMFC"), fc_mean)),
        "rel_cMTC_Th": _clean_float(_ratio(th("cMTC"), tc_mean)),
        "thick_cv_FC": _clean_float(_cv_safe(fc_th)),
        "thick_cv_MFC": _clean_float(_cv_safe(mfc_th)),
        "thick_cv_MTC": _clean_float(_cv_safe(mtc_th)),
        "ratio_Th_LM_WB": _clean_float(_ratio(wb_lat_mean, wb_med_mean)),
        "ratio_Th_LM_FC": _clean_float(_ratio(lfc_mean, mfc_mean)),
        "WB_medial_mean_Th": _clean_float(wb_med_mean),
        "WB_medial_min_Th": _clean_float(float(wb_med_valid.min()) if wb_med_valid.size else None),
        "WB_medial_mean_FCL": _clean_float(float(wb_med_fcl_valid.mean()) if wb_med_fcl_valid.size else None),
        "WB_medial_max_FCL": _clean_float(float(wb_med_fcl_valid.max()) if wb_med_fcl_valid.size else None),
        "FCL_sum_medial": _clean_float(float(medial_fcl_valid.sum()) if medial_fcl_valid.size else None),
        "FCL_n_rois_gt1pct": _clean_float(float(np.sum(all_fcl > 1.0)) if all_fcl.size else None),
        "ccMFC_Th": _clean_float(th("ccMFC")),
        "cMTC_Th": _clean_float(th("cMTC")),
        "aLFC_Vol": _clean_float(metric("aLFC", "Volume")),
        "pMFC_cAB": _clean_float(metric("pMFC", "Surface Area")),
    }


def _sigmoid(x: float) -> float:
    x_clamped = max(-50.0, min(50.0, float(x)))
    return float(1.0 / (1.0 + math.exp(-x_clamped)))


def load_kl_model(model_path: Optional[Path | str] = None) -> Dict[str, Any]:
    path = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH
    key = str(path.resolve())
    if key not in _MODEL_CACHE:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or "features" not in data or "thresholds" not in data:
            raise ValueError(f"Invalid KL model JSON: {path}")
        _MODEL_CACHE[key] = data
    return _MODEL_CACHE[key]


def predict_kl_grade(
    regions: Mapping[str, Mapping[str, Optional[float]]],
    model_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Predict KL 0-4 grade probabilities and top feature contributors."""
    model = load_kl_model(model_path)
    feat_names: List[str] = list(model["features"])
    mean = np.asarray(model["scaler_mean"], dtype=np.float64)
    scale = np.asarray(model["scaler_scale"], dtype=np.float64)
    scale = np.where(np.abs(scale) < 1e-12, 1.0, scale)

    raw_feats = extract_kl_features(regions)
    x = np.empty(len(feat_names), dtype=np.float64)
    imputed: List[str] = []
    for i, name in enumerate(feat_names):
        val = raw_feats.get(name)
        if val is None or not math.isfinite(val):
            x[i] = mean[i]
            imputed.append(name)
        else:
            x[i] = float(val)

    z = (x - mean) / scale
    thresholds = model["thresholds"]
    raw_cum: List[float] = []
    for t in ("1", "2", "3", "4"):
        head = thresholds[t]
        coef = np.asarray(head["coef"], dtype=np.float64)
        intercept = float(head["intercept"])
        raw_cum.append(_sigmoid(float(np.dot(coef, z) + intercept)))

    # Enforce monotone cumulative probabilities: P(>=1) >= P(>=2) >= P(>=3) >= P(>=4).
    cum = np.minimum.accumulate(np.asarray(raw_cum, dtype=np.float64))
    probs = np.array(
        [1.0 - cum[0], cum[0] - cum[1], cum[1] - cum[2], cum[2] - cum[3], cum[3]],
        dtype=np.float64,
    )
    probs = np.clip(probs, 0.0, 1.0)
    total = float(probs.sum())
    probs = probs / total if total > 0 else np.full(5, 0.2)

    expected_kl = float(np.dot(probs, np.arange(5, dtype=np.float64)))
    predicted_kl = int(np.clip(int(np.rint(expected_kl)), 0, 4))

    # Exact additive log-odds contributions for the clinical moderate-severe cutoff (KL >= 3).
    coef_ge3 = np.asarray(thresholds["3"]["coef"], dtype=np.float64)
    contribs: List[Dict[str, Any]] = []
    for i, name in enumerate(feat_names):
        c_val = float(coef_ge3[i] * z[i])
        label, unit = _FEATURE_META.get(name, (name, ""))
        contribs.append({
            "feature": name,
            "label": label,
            "value": _clean_float(raw_feats.get(name)),
            "unit": unit,
            "contribution": round(c_val, 4),
            "direction": "increase_risk" if c_val >= 0.0 else "decrease_risk",
        })
    contribs.sort(key=lambda item: abs(float(item["contribution"])), reverse=True)

    return {
        "model_version": str(model.get("version", "kl_ordinal_v1")),
        "predicted_kl": predicted_kl,
        "predicted_label": KL_GRADE_LABELS[predicted_kl],
        "expected_kl": round(expected_kl, 3),
        "prob_kl_ge1": round(float(cum[0]), 4),
        "prob_kl_ge2": round(float(cum[1]), 4),
        "prob_kl_ge3": round(float(cum[2]), 4),
        "prob_kl_ge4": round(float(cum[3]), 4),
        "class_probabilities": {str(k): round(float(probs[k]), 4) for k in range(5)},
        "top_contributors": contribs[:4],
        "imputed_features": imputed,
        "validation_metrics": model.get("validation_metrics", {}),
        "disclaimer": "基于 MRI 软骨形态学推断的 X 线 KL 等级参考（仅限科研使用，不作临床诊断依据）。",
    }


def _read_morph_csv(path: Path) -> Dict[str, Dict[str, Optional[float]]]:
    regions: Dict[str, Dict[str, Optional[float]]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as src:
        for row in csv.DictReader(src):
            metric = row.pop("Row", None)
            if not metric:
                continue
            for roi, text in row.items():
                if roi is not None:
                    regions.setdefault(roi.strip(), {})[metric.strip()] = _clean_float(text)
    return regions


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Predict KL 0-4 grade from MorphQuant.csv")
    ap.add_argument("--morph-csv", required=True, type=Path)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    args = ap.parse_args(argv)
    regions = _read_morph_csv(args.morph_csv)
    pred = predict_kl_grade(regions, model_path=args.model)
    print(json.dumps(pred, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
