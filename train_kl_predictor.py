#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train and export the frozen JSON cumulative ordinal KL 0-4 predictor.

Uses ONLY automatic 2D+3D Ensemble 20-ROI morphometrics (no manual GT leakage).
Evaluates both:
  1. 5-fold stratified out-of-fold metrics on the combined balanced cohort (n=163)
  2. Strict zero-overlap transfer metrics (train65 -> test98)

Exports pure numeric coefficients to models/kl_ordinal_v1.json so runtime
inference in kl_predictor.py requires only NumPy.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, mean_absolute_error, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from kl_predictor import KL_FEATURE_NAMES, extract_kl_features


def _read_morph_csv(path: Path) -> Dict[str, Dict[str, Optional[float]]]:
    regions: Dict[str, Dict[str, Optional[float]]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as src:
        for row in csv.DictReader(src):
            metric = row.pop("Row", None)
            if not metric:
                continue
            for roi, text in row.items():
                if roi is None:
                    continue
                try:
                    val = float(text)
                    val_opt = val if np.isfinite(val) else None
                except (TypeError, ValueError):
                    val_opt = None
                regions.setdefault(roi.strip(), {})[metric.strip()] = val_opt
    return regions


def _load_kl_map(xlsx_path: Path) -> Dict[str, int]:
    df = pd.read_excel(xlsx_path)
    out: Dict[str, int] = {}
    for _, row in df.iterrows():
        kl = row["KLGrade"]
        if pd.isna(kl):
            continue
        cid = f"oaizib_{int(row['CMT-ID']):03d}"
        out[cid] = int(kl)
    return out


def _fit_thresholds(X: np.ndarray, y: np.ndarray, C: float) -> Tuple[StandardScaler, Dict[str, dict]]:
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)
    heads: Dict[str, dict] = {}
    for t in (1, 2, 3, 4):
        clf = LogisticRegression(C=C, max_iter=1000, class_weight=None)
        clf.fit(Xs, (y >= t).astype(int))
        heads[str(t)] = {
            "coef": [round(float(v), 8) for v in clf.coef_.ravel().tolist()],
            "intercept": round(float(clf.intercept_[0]), 8),
        }
    return scaler, heads


def _predict_matrix(scaler: StandardScaler, heads: Dict[str, dict], X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    Xs = scaler.transform(X)
    p_cols = []
    for t in ("1", "2", "3", "4"):
        coef = np.asarray(heads[t]["coef"], dtype=np.float64)
        b = float(heads[t]["intercept"])
        logits = np.clip(Xs @ coef + b, -50.0, 50.0)
        p_cols.append(1.0 / (1.0 + np.exp(-logits)))
    cum = np.minimum.accumulate(np.column_stack(p_cols), axis=1)
    probs = np.column_stack([1.0 - cum[:, 0], cum[:, 0] - cum[:, 1], cum[:, 1] - cum[:, 2], cum[:, 2] - cum[:, 3], cum[:, 3]])
    probs = np.clip(probs, 0.0, 1.0)
    probs /= probs.sum(axis=1, keepdims=True)
    exp_kl = (probs * np.arange(5, dtype=np.float64)[None, :]).sum(axis=1)
    pred_kl = np.clip(np.rint(exp_kl).astype(int), 0, 4)
    return cum, exp_kl, pred_kl


def _summarize_metrics(y: np.ndarray, cum: np.ndarray, exp_kl: np.ndarray, pred_kl: np.ndarray) -> Dict[str, float]:
    return {
        "n": int(len(y)),
        "auc_kl_ge2": round(float(roc_auc_score(y >= 2, cum[:, 1])), 4),
        "auc_kl_ge3": round(float(roc_auc_score(y >= 3, cum[:, 2])), 4),
        "auc_kl_ge4": round(float(roc_auc_score(y >= 4, cum[:, 3])), 4),
        "qwk": round(float(cohen_kappa_score(y, pred_kl, weights="quadratic")), 4),
        "mae": round(float(mean_absolute_error(y, exp_kl)), 4),
        "within_1_grade_pct": round(float(np.mean(np.abs(y - pred_kl) <= 1) * 100.0), 2),
        "exact_grade_pct": round(float(np.mean(y == pred_kl) * 100.0), 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Train frozen KL 0-4 ordinal logistic model")
    ap.add_argument("--train-dir", type=Path, default=Path(r"E:\OAIZIB-CM\morph_compare_79\ensemble"))
    ap.add_argument("--test-dir", type=Path, default=Path(r"E:\OAIZIB-CM\morph_compare_103\ensemble"))
    ap.add_argument("--train-info", type=Path, default=Path(r"E:\OAIZIB-CM\info\subInfo_train.xlsx"))
    ap.add_argument("--test-info", type=Path, default=Path(r"E:\OAIZIB-CM\info\subInfo_test.xlsx"))
    ap.add_argument("--reg-c", type=float, default=1.0)
    ap.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "models" / "kl_ordinal_v1.json")
    args = ap.parse_args()

    kl_tr = _load_kl_map(args.train_info)
    kl_te = _load_kl_map(args.test_info)

    rows: List[dict] = []
    for split, folder, kl_map in (
        ("train65", args.train_dir, kl_tr),
        ("test98", args.test_dir, kl_te),
    ):
        for case_dir in sorted(folder.iterdir()):
            if not case_dir.is_dir() or case_dir.name not in kl_map:
                continue
            mq = case_dir / "MorphQuant.csv"
            if not mq.is_file():
                continue
            feats = extract_kl_features(_read_morph_csv(mq))
            feats["case_id"] = case_dir.name
            feats["split"] = split
            feats["KL"] = kl_map[case_dir.name]
            rows.append(feats)

    df = pd.DataFrame(rows).drop_duplicates("case_id").reset_index(drop=True)
    X = df[KL_FEATURE_NAMES].to_numpy(dtype=np.float64)
    y = df["KL"].to_numpy(dtype=int)

    # Impute any rare missing values with column mean (recorded in JSON scaler_mean).
    col_means = np.nanmean(X, axis=0)
    col_means = np.where(np.isfinite(col_means), col_means, 0.0)
    bad = ~np.isfinite(X)
    if np.any(bad):
        X[bad] = np.take(col_means, np.where(bad)[1])

    # 1. 5-fold stratified OOF metrics across combined cohort (n=163)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_cum = np.zeros((len(y), 4), dtype=np.float64)
    oof_exp = np.zeros(len(y), dtype=np.float64)
    oof_pred = np.zeros(len(y), dtype=int)
    for tr_idx, va_idx in skf.split(X, y):
        sc_f, heads_f = _fit_thresholds(X[tr_idx], y[tr_idx], args.reg_c)
        c_f, e_f, p_f = _predict_matrix(sc_f, heads_f, X[va_idx])
        oof_cum[va_idx], oof_exp[va_idx], oof_pred[va_idx] = c_f, e_f, p_f
    oof_metrics = _summarize_metrics(y, oof_cum, oof_exp, oof_pred)

    # 2. Strict zero-overlap transfer metrics (train65 -> test98)
    tr_mask = (df["split"] == "train65").to_numpy()
    te_mask = (df["split"] == "test98").to_numpy()
    sc_t, heads_t = _fit_thresholds(X[tr_mask], y[tr_mask], args.reg_c)
    cum_t, exp_t, pred_t = _predict_matrix(sc_t, heads_t, X[te_mask])
    transfer_metrics = _summarize_metrics(y[te_mask], cum_t, exp_t, pred_t)

    # 3. Fit final production weights on combined balanced ensemble cohort
    final_scaler, final_heads = _fit_thresholds(X, y, args.reg_c)
    kl_counts = {str(k): int(np.sum(y == k)) for k in range(5)}
    payload = {
        "version": "kl_ordinal_v1",
        "model_type": "cumulative_ordinal_logistic_l2",
        "reg_c": float(args.reg_c),
        "trained_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "training_source": "OAIZIB-CM automatic 2D+3D Ensemble 20-ROI morphometrics (n=163)",
        "kl_distribution": kl_counts,
        "features": KL_FEATURE_NAMES,
        "scaler_mean": [round(float(v), 8) for v in final_scaler.mean_.tolist()],
        "scaler_scale": [round(float(v), 8) for v in final_scaler.scale_.tolist()],
        "thresholds": final_heads,
        "validation_metrics": {
            "oof_5fold_combined": oof_metrics,
            "strict_transfer_train65_to_test98": transfer_metrics,
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved model: {args.output}")
    print(f"Cohort size: {len(y)}, KL distribution: {kl_counts}")
    print(f"OOF 5-fold (n={len(y)}): {json.dumps(oof_metrics)}")
    print(f"Strict transfer (train65->test98): {json.dumps(transfer_metrics)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
