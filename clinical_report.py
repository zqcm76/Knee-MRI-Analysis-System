#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generic one-page A4 clinical/research quantitative knee MRI report engine.

Computes OA spatial biomarkers, 4-compartment summaries, tAB/cAB/dAB area
audits, risk stratification, and renders print-ready A4 PDF/PNG reports from
standard pipeline outputs without dataset-specific paths or Excel metadata.

For research use only — not a medical device and not for clinical diagnosis.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import tempfile
import xml.etree.ElementTree as ET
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
WB_MEDIAL = ["ecMFC", "ccMFC", "icMFC", "cMTC", "eMTC"]
WB_LATERAL = ["ecLFC", "ccLFC", "icLFC", "cLTC", "eLTC"]
COMPARTMENTS = ["MTC", "cMFC", "LTC", "cLFC"]

ROI_ZH_NAMES: Dict[str, str] = {
    "aMFC": "内侧股骨前区",
    "ecMFC": "内侧股骨中央外缘区",
    "ccMFC": "内侧股骨中央核心区",
    "icMFC": "内侧股骨中央内缘区",
    "pMFC": "内侧股骨后区",
    "aLFC": "外侧股骨前区",
    "ecLFC": "外侧股骨中央外缘区",
    "ccLFC": "外侧股骨中央核心区",
    "icLFC": "外侧股骨中央内缘区",
    "pLFC": "外侧股骨后区",
    "aMTC": "内侧胫骨前区",
    "eMTC": "内侧胫骨外缘区",
    "pMTC": "内侧胫骨后区",
    "iMTC": "内侧胫骨内缘区",
    "cMTC": "内侧胫骨中央区",
    "aLTC": "外侧胫骨前区",
    "eLTC": "外侧胫骨外缘区",
    "pLTC": "外侧胫骨后区",
    "iLTC": "外侧胫骨内缘区",
    "cLTC": "外侧胫骨中央区",
}
COMPARTMENT_ZH_NAMES: Dict[str, str] = {
    "MFC": "内侧股骨",
    "LFC": "外侧股骨",
    "MTC": "内侧胫骨",
    "LTC": "外侧胫骨",
    "cMFC": "内侧股骨承重区",
    "cLFC": "外侧股骨承重区",
}
REPORT_TEMPLATE_VERSION = "zh_v2"


def roi_zh(code: Optional[str]) -> str:
    if not code:
        return "—"
    return ROI_ZH_NAMES.get(str(code), str(code))


def compartment_zh(code: Optional[str]) -> str:
    if not code:
        return "—"
    return COMPARTMENT_ZH_NAMES.get(str(code), str(code))

HEALTHY_REFERENCE: Dict[str, Any] = {
    "source": "OAIZIB-CM unseen KL=0 reference cohort (n=21)",
    "compartment_mean_th_mm": {"MFC": 2.92, "LFC": 3.07, "MTC": 2.41, "LTC": 2.51},
    "spatial_biomarkers": {
        "grad_cMTC_vs_periMTC": {
            "label": "内侧胫骨中央-边缘梯度",
            "median": 0.85,
            "iqr": [0.61, 1.06],
            "unit": "mm",
            "direction": "lower_worse",
        },
        "grad_ccMFC_vs_periMFC": {
            "label": "内侧股骨中央-边缘梯度",
            "median": 0.19,
            "iqr": [-0.06, 0.38],
            "unit": "mm",
            "direction": "lower_worse",
        },
        "rel_aLFC_Th": {
            "label": "外侧股骨前区相对厚度",
            "median": 1.01,
            "iqr": [0.98, 1.09],
            "unit": "比值",
            "direction": "higher_worse",
        },
        "rel_ccMFC_Th": {
            "label": "内侧股骨中央核心区相对厚度",
            "median": 1.08,
            "iqr": [1.02, 1.13],
            "unit": "比值",
            "direction": "lower_worse",
        },
        "thick_cv_FC": {
            "label": "股骨厚度空间变异系数 (CV)",
            "median": 0.15,
            "iqr": [0.13, 0.16],
            "unit": "比值",
            "direction": "higher_worse",
        },
    },
}

UNITS: Dict[str, str] = {
    "FCL": "%",
    "Mean Thickness": "mm",
    "Surface Area": "mm²",
    "Volume": "mm³",
}


def _clean_float(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        x = float(val)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _mean_valid(values: Sequence[Optional[float]]) -> Optional[float]:
    valid = [v for v in values if v is not None and math.isfinite(v)]
    if not valid:
        return None
    return float(np.mean(valid))


def _read_matrix_csv(path: Path) -> Dict[str, Dict[str, Optional[float]]]:
    """Read MorphQuant.csv or MorphQuant_Compartments.csv into {col: {metric: val}}."""
    out: Dict[str, Dict[str, Optional[float]]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as src:
        reader = csv.DictReader(src)
        for row in reader:
            metric = row.pop("Row", None)
            if not metric:
                continue
            for col_name, text in row.items():
                if col_name is None:
                    continue
                out.setdefault(col_name.strip(), {})[metric.strip()] = _clean_float(text)
    return out


def _read_areas_csv(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as src:
        for row in csv.DictReader(src):
            roi = (row.get("ROI") or "").strip()
            if not roi:
                continue
            rows.append({
                "ROI": roi,
                "tAB_mm2": _clean_float(row.get("tAB_mm2")),
                "cAB_mm2": _clean_float(row.get("cAB_mm2")),
                "dAB_mm2": _clean_float(row.get("dAB_mm2")),
                "FCL_percent": _clean_float(row.get("FCL_percent")),
            })
    return rows


def compute_summary_from_regions(
    regions: Mapping[str, Mapping[str, Optional[float]]],
    *,
    compartments: Optional[Mapping[str, Mapping[str, Optional[float]]]] = None,
    areas: Optional[Sequence[Mapping[str, Any]]] = None,
    qc: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute OA spatial biomarkers and risk stratification from region metrics dict."""
    def th(roi: str) -> Optional[float]:
        return _clean_float((regions.get(roi) or {}).get("Mean Thickness"))

    def fcl(roi: str) -> Optional[float]:
        return _clean_float((regions.get(roi) or {}).get("FCL"))

    def vol(roi: str) -> Optional[float]:
        return _clean_float((regions.get(roi) or {}).get("Volume"))

    peri_mtc_mean = _mean_valid([th(r) for r in ("aMTC", "eMTC", "pMTC", "iMTC")])
    grad_cmtc = (
        float(th("cMTC") - peri_mtc_mean)  # type: ignore[operator]
        if th("cMTC") is not None and peri_mtc_mean is not None
        else None
    )

    peri_mfc_mean = _mean_valid([th(r) for r in ("aMFC", "ecMFC", "icMFC", "pMFC")])
    grad_ccmfc = (
        float(th("ccMFC") - peri_mfc_mean)  # type: ignore[operator]
        if th("ccMFC") is not None and peri_mfc_mean is not None
        else None
    )

    fc_th_vals = [th(r) for r in (MFC + LFC) if th(r) is not None]
    fc_mean_th = float(np.mean(fc_th_vals)) if fc_th_vals else None
    fc_std_th = float(np.std(fc_th_vals, ddof=1)) if len(fc_th_vals) >= 2 else None
    thick_cv_fc = (
        float(fc_std_th / fc_mean_th)
        if fc_std_th is not None and fc_mean_th is not None and fc_mean_th > 1e-9
        else None
    )
    rel_alfc_th = (
        float(th("aLFC") / fc_mean_th)  # type: ignore[operator]
        if th("aLFC") is not None and fc_mean_th is not None and fc_mean_th > 1e-9
        else None
    )
    rel_ccmfc_th = (
        float(th("ccMFC") / fc_mean_th)  # type: ignore[operator]
        if th("ccMFC") is not None and fc_mean_th is not None and fc_mean_th > 1e-9
        else None
    )

    wb_med_th = _mean_valid([th(r) for r in WB_MEDIAL])
    wb_lat_th = _mean_valid([th(r) for r in WB_LATERAL])
    wb_lat_med_ratio = (
        float(wb_lat_th / wb_med_th)
        if wb_lat_th is not None and wb_med_th is not None and wb_med_th > 1e-9
        else None
    )

    comp_mean_th = {
        "MFC": _clean_float(_mean_valid([th(r) for r in MFC])),
        "LFC": _clean_float(_mean_valid([th(r) for r in LFC])),
        "MTC": _clean_float(_mean_valid([th(r) for r in MTC])),
        "LTC": _clean_float(_mean_valid([th(r) for r in LTC])),
    }

    fcl_pairs = [(r, fcl(r)) for r in ROIS if fcl(r) is not None]
    if fcl_pairs:
        max_fcl_roi, max_fcl_val = max(fcl_pairs, key=lambda kv: float(kv[1]))  # type: ignore[arg-type]
        n_fcl_ge5 = sum(1 for _, v in fcl_pairs if float(v) >= 5.0)  # type: ignore[arg-type]
        n_fcl_ge20 = sum(1 for _, v in fcl_pairs if float(v) >= 20.0)  # type: ignore[arg-type]
    else:
        max_fcl_roi, max_fcl_val, n_fcl_ge5, n_fcl_ge20 = None, None, 0, 0

    vol_vals = [vol(r) for r in ROIS if vol(r) is not None]
    total_vol_cm3 = float(sum(float(v) for v in vol_vals) / 1000.0) if vol_vals else None  # type: ignore[arg-type]

    wb_med_fcl_vals = [float(fcl(r)) for r in WB_MEDIAL if fcl(r) is not None]  # type: ignore[arg-type]
    wb_med_max_fcl = max(wb_med_fcl_vals) if wb_med_fcl_vals else 0.0

    # Risk stratification grounded in OAIZIB-CM spatial biomarkers.
    high_reasons: List[str] = []
    mod_reasons: List[str] = []
    if wb_med_max_fcl >= 15.0:
        high_reasons.append(f"内侧承重区最大 FCL={wb_med_max_fcl:.1f}% (≥15%)")
    elif wb_med_max_fcl >= 5.0:
        mod_reasons.append(f"内侧承重区最大 FCL={wb_med_max_fcl:.1f}% (≥5%)")
    if thick_cv_fc is not None:
        if thick_cv_fc >= 0.22:
            high_reasons.append(f"股骨厚度空间 CV={thick_cv_fc:.3f} (≥0.22)")
        elif thick_cv_fc >= 0.17:
            mod_reasons.append(f"股骨厚度空间 CV={thick_cv_fc:.3f} (≥0.17)")
    if grad_ccmfc is not None and grad_ccmfc <= -0.35:
        high_reasons.append(f"内侧股骨中央-边缘梯度={grad_ccmfc:+.2f} mm (≤-0.35 mm)")
    if grad_cmtc is not None and grad_cmtc <= 0.45:
        mod_reasons.append(f"内侧胫骨中央-边缘梯度={grad_cmtc:+.2f} mm (≤0.45 mm)")

    if high_reasons:
        risk_level, risk_label, risk_reasons = "high", "重度退变风险 (High Risk)", high_reasons + mod_reasons
    elif mod_reasons:
        risk_level, risk_label, risk_reasons = "moderate", "中度退变风险 (Moderate)", mod_reasons
    else:
        risk_level, risk_label, risk_reasons = "low", "低风险 / 结构完整 (Low)", ["核心承重区厚度分布与覆盖完整"]

    clean_regions: Dict[str, Dict[str, Optional[float]]] = {}
    for roi, vals in regions.items():
        clean_regions[str(roi)] = {k: _clean_float(v) for k, v in vals.items()}

    clean_comps: Dict[str, Dict[str, Optional[float]]] = {}
    if compartments:
        for comp, vals in compartments.items():
            clean_comps[str(comp)] = {k: _clean_float(v) for k, v in vals.items()}

    clean_areas: List[Dict[str, Any]] = []
    if areas:
        for item in areas:
            clean_areas.append({
                "ROI": str(item.get("ROI", "")),
                "tAB_mm2": _clean_float(item.get("tAB_mm2")),
                "cAB_mm2": _clean_float(item.get("cAB_mm2")),
                "dAB_mm2": _clean_float(item.get("dAB_mm2")),
                "FCL_percent": _clean_float(item.get("FCL_percent")),
            })

    clean_qc: Optional[Dict[str, Any]] = dict(qc) if qc is not None else None

    kl_prediction: Optional[Dict[str, Any]] = None
    try:
        from kl_predictor import predict_kl_grade

        kl_prediction = predict_kl_grade(clean_regions)
    except Exception:
        kl_prediction = None

    return {
        "regions": clean_regions,
        "compartments": clean_comps,
        "areas": clean_areas,
        "compartment_mean_th": comp_mean_th,
        "spatial_biomarkers": {
            "grad_cMTC_vs_periMTC": _clean_float(grad_cmtc),
            "grad_ccMFC_vs_periMFC": _clean_float(grad_ccmfc),
            "rel_aLFC_Th": _clean_float(rel_alfc_th),
            "rel_ccMFC_Th": _clean_float(rel_ccmfc_th),
            "thick_cv_FC": _clean_float(thick_cv_fc),
            "wb_medial_mean_th": _clean_float(wb_med_th),
            "wb_lateral_mean_th": _clean_float(wb_lat_th),
            "wb_lat_med_ratio": _clean_float(wb_lat_med_ratio),
            "max_fcl_roi": max_fcl_roi,
            "max_fcl_percent": _clean_float(max_fcl_val),
            "n_rois_fcl_ge5": int(n_fcl_ge5),
            "n_rois_fcl_ge20": int(n_fcl_ge20),
            "total_cartilage_volume_cm3": _clean_float(total_vol_cm3),
        },
        "healthy_reference": HEALTHY_REFERENCE,
        "risk": {
            "level": risk_level,
            "label": risk_label,
            "reasons": risk_reasons,
        },
        "kl_prediction": kl_prediction,
        "qc": clean_qc,
        "units": UNITS,
    }


def compute_morphometry_summary(
    morph_csv: Path | str,
    compartments_csv: Optional[Path | str] = None,
    areas_csv: Optional[Path | str] = None,
    qc_json: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Read pipeline CSV/JSON artifacts and return a JSON-safe quantitative summary."""
    morph_path = Path(morph_csv)
    regions = _read_matrix_csv(morph_path)

    comp_data = None
    if compartments_csv is not None and Path(compartments_csv).is_file():
        comp_data = _read_matrix_csv(Path(compartments_csv))

    area_rows = None
    if areas_csv is not None and Path(areas_csv).is_file():
        area_rows = _read_areas_csv(Path(areas_csv))

    qc_data = None
    if qc_json is not None and Path(qc_json).is_file():
        qc_data = json.loads(Path(qc_json).read_text(encoding="utf-8"))

    return compute_summary_from_regions(
        regions,
        compartments=comp_data,
        areas=area_rows,
        qc=qc_data,
    )


def _load_vtp_assessed_surface(
    vtp_path: Path | str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Parse ASCII XML VTP exported by thickness_export.py without VTK.

    Returns (points_ras_mm [N,3], faces_assessed [K,3], thickness_mm [K], covered_flags [K]).
    """
    tree = ET.parse(str(vtp_path))
    piece = tree.getroot().find(".//Piece")
    if piece is None:
        raise ValueError(f"Invalid VTP (missing Piece): {vtp_path}")

    pts_el = piece.find("./Points/DataArray")
    conn_el = piece.find("./Polys/DataArray[@Name='connectivity']")
    cov_el = piece.find("./CellData/DataArray[@Name='coverage_class']")
    th_el = piece.find("./CellData/DataArray[@Name='thickness_mm']")
    if pts_el is None or conn_el is None or cov_el is None or th_el is None:
        raise ValueError(f"VTP missing required arrays: {vtp_path}")

    points = np.fromstring(pts_el.text or "", sep=" ", dtype=np.float64).reshape(-1, 3)
    faces = np.fromstring(conn_el.text or "", sep=" ", dtype=np.int64).reshape(-1, 3)
    cov = np.fromstring(cov_el.text or "", sep=" ", dtype=np.int64)
    th = np.fromstring(th_el.text or "", sep=" ", dtype=np.float64)

    keep = cov != 0
    if not np.any(keep):
        return (
            points,
            np.empty((0, 3), dtype=np.int64),
            np.empty((0,), dtype=np.float64),
            np.empty((0,), dtype=bool),
        )
    return points, faces[keep], th[keep], (cov[keep] == 1)


def _norm_mri(arr: np.ndarray) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float32)
    valid = x[np.isfinite(x) & (x > 0)]
    if valid.size:
        lo, hi = np.percentile(valid, [1.5, 99.2])
    else:
        lo, hi = float(np.min(x)), float(np.max(x))
    return np.clip((x - lo) / (hi - lo + 1e-8), 0.0, 1.0)


def _boundary_2d(mask: np.ndarray) -> np.ndarray:
    from scipy import ndimage

    m = mask.astype(bool)
    if not m.any():
        return np.zeros_like(m)
    return m & ~ndimage.binary_erosion(m, structure=np.ones((3, 3), bool))


def _load_canonical_array(path: Path | str) -> Tuple[np.ndarray, Tuple[float, float, float]]:
    import nibabel as nib

    img = nib.load(str(path), mmap=False)
    try:
        can = nib.as_closest_canonical(img)
        arr = np.asarray(can.dataobj).copy()
        zooms = tuple(float(z) for z in can.header.get_zooms()[:3])
    finally:
        img.uncache()
        del img
    return arr, zooms


def _select_sagittal_slice(seg: np.ndarray, wseg: np.ndarray) -> int:
    """Dynamically pick a representative medial weight-bearing sagittal slice."""
    nx = seg.shape[0]
    best_s = nx // 2
    best_score = -1.0
    for s in range(nx):
        mtc_count = int(np.count_nonzero(seg[s] == 4))
        if mtc_count < 50:
            continue
        gap = int(np.count_nonzero(np.isin(wseg[s], [2, 4]) & ~np.isin(seg[s], [2, 4])))
        fc_count = int(np.count_nonzero(seg[s] == 2))
        score = gap * 6.0 + mtc_count * 0.8 + fc_count * 0.15
        if score > best_score:
            best_score = score
            best_s = s
    if best_score < 0:
        idx = np.argwhere(np.isin(seg, [2, 4, 5]))
        if len(idx):
            best_s = int(np.median(idx[:, 0]))
    return best_s


def _render_vtp_surface(
    ax: Any,
    pts_mm: np.ndarray,
    faces: np.ndarray,
    th_f: np.ndarray,
    cov_f: np.ndarray,
    view: str = "inferior",
    denuded_hex: str = "#E11D48",
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    import matplotlib.colors
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import Normalize

    if len(faces) == 0:
        return (-10.0, 10.0), (-10.0, 10.0)
    v0, v1, v2 = pts_mm[faces[:, 0]], pts_mm[faces[:, 1]], pts_mm[faces[:, 2]]
    tri_n = np.cross(v1 - v0, v2 - v0)
    tri_n = tri_n / (np.linalg.norm(tri_n, axis=1, keepdims=True) + 1e-9)
    if view == "inferior":
        depth = -(v0[:, 2] + v1[:, 2] + v2[:, 2]) / 3.0
        light = np.array([0.25, 0.30, -0.92])
    else:
        depth = (v0[:, 2] + v1[:, 2] + v2[:, 2]) / 3.0
        light = np.array([0.25, 0.30, 0.92])
    light = light / np.linalg.norm(light)
    shade = 0.72 + 0.28 * np.clip(np.abs(np.sum(tri_n * light[None, :], axis=1)), 0.0, 1.0)
    cmap = plt.get_cmap("viridis")
    norm = Normalize(vmin=0.0, vmax=4.5)
    th_safe = np.where(np.isfinite(th_f) & (th_f >= 0.0), np.clip(th_f, 0.0, 4.5), 0.0)
    cols = cmap(norm(th_safe))
    cols[~cov_f] = np.array(matplotlib.colors.to_rgba(denuded_hex), dtype=np.float64)
    order = np.argsort(depth)
    cols_s = cols[order].copy()
    cols_s[:, :3] = np.clip(cols_s[:, :3] * shade[order, None], 0.0, 1.0)
    polys = pts_mm[faces[order]][:, :, :2]
    coll = PolyCollection(
        polys, facecolors=cols_s, edgecolors="none", antialiaseds=False, rasterized=True
    )
    ax.add_collection(coll)
    xs = polys[:, :, 0]
    ys = polys[:, :, 1]
    return (float(xs.min()), float(xs.max())), (float(ys.min()), float(ys.max()))


def generate_clinical_report(
    image_path: Path | str,
    seg_path: Path | str,
    warped_seg_path: Path | str,
    morph_csv: Path | str,
    out_pdf: Path | str,
    out_png: Optional[Path | str] = None,
    *,
    compartments_csv: Optional[Path | str] = None,
    areas_csv: Optional[Path | str] = None,
    qc_json: Optional[Path | str] = None,
    femur_vtp: Optional[Path | str] = None,
    tibia_vtp: Optional[Path | str] = None,
    case_id: str = "case",
    knee_side: str = "right",
    seg_mode: Optional[str] = None,
    patient_meta: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Generate a print-ready A4 portrait PDF (and optional PNG) quantitative report."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.patches import FancyBboxPatch

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["pdf.fonttype"] = 42

    summary = compute_morphometry_summary(
        morph_csv,
        compartments_csv=compartments_csv,
        areas_csv=areas_csv,
        qc_json=qc_json,
    )
    regions = summary["regions"]
    bm = summary["spatial_biomarkers"]
    risk = summary["risk"]
    qc = summary["qc"] or {}

    img_arr, zooms = _load_canonical_array(image_path)
    img = _norm_mri(img_arr)
    seg_arr, _ = _load_canonical_array(seg_path)
    seg = np.rint(seg_arr).astype(np.int16)
    wseg_arr, _ = _load_canonical_array(warped_seg_path)
    wseg = np.rint(wseg_arr).astype(np.int16)

    c_navy = "#0F2942"
    c_blue = "#1B4F72"
    c_teal = "#0F766E"
    c_red = "#BE123C"
    c_amber = "#D97706"
    c_text = "#0F172A"
    c_muted = "#475569"
    c_border = "#CBD5E1"
    c_bg = "#FFFFFF"
    c_card = "#F8FAFC"
    c_prior = "#00D4FF"
    c_denuded = "#E11D48"

    tissue_rgb = {
        1: (0.94, 0.65, 0.14),
        2: (0.16, 0.78, 0.46),
        3: (0.24, 0.68, 0.91),
        4: (0.95, 0.78, 0.18),
    }

    risk_styles = {
        "high": (c_red, "#FFF1F2"),
        "moderate": (c_amber, "#FFFBEB"),
        "low": (c_teal, "#ECFDF5"),
    }
    risk_col, risk_bg = risk_styles.get(risk["level"], (c_teal, "#ECFDF5"))

    # Dynamic sagittal slice crop around joint cartilage
    s_idx = _select_sagittal_slice(seg, wseg)
    jidx = np.argwhere(np.isin(wseg[s_idx], [2, 4, 5]) | np.isin(seg[s_idx], [2, 4, 5]))
    if len(jidx):
        ym = int(np.median(jidx[:, 0]))
        zm = int(np.percentile(jidx[:, 1], 48))
    else:
        ym, zm = img.shape[1] // 2, img.shape[2] // 2
    half_y = min(95, img.shape[1] // 2)
    half_z = min(75, img.shape[2] // 2)
    y0 = max(0, ym - half_y)
    y1 = min(img.shape[1], y0 + 2 * half_y)
    z0 = max(0, zm - half_z)
    z1 = min(img.shape[2], z0 + 2 * half_z)
    zg = np.fliplr(img[s_idx, y0:y1, z0:z1].T)
    zs = np.fliplr(seg[s_idx, y0:y1, z0:z1].T)
    zw = np.fliplr(wseg[s_idx, y0:y1, z0:z1].T)

    # Create A4 Portrait Canvas (8.27 x 11.69 inches)
    fig = plt.figure(figsize=(8.27, 11.69), facecolor=c_bg)
    ax = fig.add_axes([0, 0, 1, 1], zorder=1)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # 1. Header Banner
    ax.add_patch(
        FancyBboxPatch((0.0, 0.918), 1.0, 0.082, boxstyle="square,pad=0.0",
                       facecolor=c_navy, edgecolor="none", zorder=2)
    )
    ax.text(0.035, 0.968, "BoneAnchor · 膝关节 MRI 软骨形态学定量分析报告",
            color="#FFFFFF", fontsize=14.2, fontweight="bold", ha="left", va="center", zorder=3)
    ax.text(0.035, 0.938,
            "Automated 3D Knee Cartilage Morphometrics  ·  nnU-Net v2 + uniGradICON + GPU 20-ROI Engine",
            color="#CBD5E1", fontsize=7.4, ha="left", va="center", zorder=3)

    qc_ok = bool(qc.get("operational_qc_pass", True)) if qc else True
    femur_dice = _clean_float(qc.get("femur_dice"))
    union_assd = _clean_float(qc.get("bone_union_assd_mm"))
    qc_sub = (
        f"Femur Dice {femur_dice:.3f} · ASSD {union_assd:.2f} mm"
        if femur_dice is not None and union_assd is not None
        else "未提供配准 QC 明细"
    )
    ax.add_patch(
        FancyBboxPatch((0.768, 0.935), 0.197, 0.044,
                       boxstyle="round,pad=0.0,rounding_size=0.006",
                       facecolor=c_teal if qc_ok else c_red,
                       edgecolor="#FFFFFF", lw=0.8, zorder=3)
    )
    ax.text(0.866, 0.962, "配准质控通过 (QC PASS)" if qc_ok else "配准需人工复核",
            color="#FFFFFF", fontsize=7.4, fontweight="bold", ha="center", va="center", zorder=4)
    ax.text(0.866, 0.944, qc_sub, color="#CCFBF1", fontsize=6.1, ha="center", va="center", zorder=4)

    # 2. Case & Acquisition Info Strip
    side_str = "右膝 (Right)" if knee_side == "right" else "左膝 (Left)"
    seg_mode_map = {
        "ensemble": "nnU-Net v2 (2D+3D Ensemble)",
        "2d": "nnU-Net v2 (2D U-Net)",
        "3d_fullres": "nnU-Net v2 (3D Full-Res)",
    }
    seg_mode_str = seg_mode_map.get(str(seg_mode or ""), str(seg_mode or "Auto / Reference"))
    extra_meta = ""
    if patient_meta:
        parts = [f"{k}: {v}" for k, v in patient_meta.items() if v is not None and str(v).strip()]
        if parts:
            extra_meta = "   |   " + " · ".join(parts)
    ax.add_patch(
        FancyBboxPatch((0.032, 0.858), 0.936, 0.048,
                       boxstyle="round,pad=0.0,rounding_size=0.006",
                       facecolor=c_card, edgecolor=c_border, lw=0.8, zorder=2)
    )
    ax.text(0.048, 0.891, f"病例标识：{case_id}   |   检查侧别：{side_str}{extra_meta}",
            color=c_text, fontsize=7.5, fontweight="bold", ha="left", va="center", zorder=3)
    ax.text(0.048, 0.870,
            f"体素间距：{zooms[0]:.2f}×{zooms[1]:.2f}×{zooms[2]:.2f} mm³   |   分割模式：{seg_mode_str}   |   参考切片：Sagittal #{s_idx + 1}",
            color=c_muted, fontsize=6.9, ha="left", va="center", zorder=3)

    # 3. Four Executive Biomarker KPI Cards
    g_cmtc = bm.get("grad_cMTC_vs_periMTC")
    g_ccmfc = bm.get("grad_ccMFC_vs_periMFC")
    cv_fc = bm.get("thick_cv_FC")
    max_fcl_roi = bm.get("max_fcl_roi") or "—"
    max_fcl_val = bm.get("max_fcl_percent")
    n_fcl_ge5 = bm.get("n_rois_fcl_ge5", 0)
    tot_vol = bm.get("total_cartilage_volume_cm3")
    wb_med = bm.get("wb_medial_mean_th")
    wb_lat = bm.get("wb_lateral_mean_th")
    wb_ratio = bm.get("wb_lat_med_ratio")

    kl = summary.get("kl_prediction")
    if kl is not None:
        kl_grade = int(kl["predicted_kl"])
        if kl_grade >= 3:
            kl_col, kl_bg = c_red, "#FFF1F2"
        elif kl_grade == 2:
            kl_col, kl_bg = c_amber, "#FFFBEB"
        else:
            kl_col, kl_bg = c_teal, "#ECFDF5"
        kpi1 = (
            "AI 推断 KL 分级（科研参考）",
            f"KL-{kl_grade}（期望 {kl['expected_kl']:.2f}）",
            kl_col,
            kl_bg,
            f"P(≥2) {kl['prob_kl_ge2']*100:.0f}% · P(≥3) {kl['prob_kl_ge3']*100:.0f}% · FCL≥5%:{n_fcl_ge5}/20",
        )
    else:
        kpi1 = (
            "结构退变风险评估",
            risk["label"],
            risk_col,
            risk_bg,
            f"异常缺损亚区 (FCL≥5%)：{n_fcl_ge5} / 20",
        )

    kpi_specs = [
        kpi1,
        (
            "内侧中央-边缘梯度 (mm)",
            f"{g_cmtc:+.2f} / {g_ccmfc:+.2f}" if g_cmtc is not None and g_ccmfc is not None else "—",
            c_red if (g_ccmfc is not None and g_ccmfc <= -0.35) else c_teal,
            "#FFFFFF",
            "内侧胫骨中央 / 内侧股骨核心（参考 +0.85 / +0.19）",
        ),
        (
            "最重全层软骨缺损区",
            f"{roi_zh(max_fcl_roi)} · {max_fcl_val:.1f}%" if max_fcl_val is not None else "—",
            c_red if (max_fcl_val is not None and max_fcl_val >= 15.0) else c_text,
            "#FFFFFF",
            f"软骨总体积：{tot_vol:.2f} cm³" if tot_vol is not None else "软骨总体积：—",
        ),
        (
            "股骨厚度空间变异与承重比",
            f"CV = {cv_fc:.3f}" if cv_fc is not None else "—",
            c_red if (cv_fc is not None and cv_fc >= 0.22) else c_blue,
            "#FFFFFF",
            (
                f"内/外 {wb_med:.2f}/{wb_lat:.2f} mm (比 {wb_ratio:.2f})"
                if wb_med is not None and wb_lat is not None and wb_ratio is not None
                else "健康参考 CV ~0.15"
            ),
        ),
    ]
    kw, kgap = 0.225, 0.012
    for i, (ktitle, kval, kcol, kbg, ksub) in enumerate(kpi_specs):
        kx = 0.032 + i * (kw + kgap)
        ax.add_patch(
            FancyBboxPatch((kx, 0.778), kw, 0.068,
                           boxstyle="round,pad=0.0,rounding_size=0.006",
                           facecolor=kbg, edgecolor=kcol if i == 0 else c_border,
                           lw=1.1 if i == 0 else 0.8, zorder=2)
        )
        ax.text(kx + 0.010, 0.832, ktitle, color=c_muted, fontsize=6.7, fontweight="bold", ha="left", va="center", zorder=3)
        ax.text(kx + 0.010, 0.808, kval, color=kcol, fontsize=7.6 if i in (0, 2) else 9.1, fontweight="bold", ha="left", va="center", zorder=3)
        ax.text(kx + 0.010, 0.788, ksub, color=c_muted, fontsize=5.2 if i == 1 else 5.8, ha="left", va="center", zorder=3)

    # 4. Visual Panels Section
    ax.text(0.032, 0.758, "一、多维影像与三维软骨表面定量可视化",
            color=c_navy, fontsize=9.4, fontweight="bold", ha="left", va="center")
    ax.plot([0.032, 0.968], [0.747, 0.747], color=c_blue, lw=1.0)

    # Panel 1: Sagittal alignment
    ax.add_patch(
        FancyBboxPatch((0.032, 0.515), 0.305, 0.224,
                       boxstyle="round,pad=0.0,rounding_size=0.006",
                       facecolor=c_card, edgecolor=c_border, lw=0.8, zorder=2)
    )
    ax.text(0.184, 0.728, "内侧承重区矢状位配准与缺损叠加",
            color=c_text, fontsize=7.5, fontweight="bold", ha="center", va="center", zorder=3)
    ax_m = fig.add_axes([0.044, 0.542, 0.280, 0.174], zorder=5)
    rgb = np.stack([zg, zg, zg], axis=-1).copy()
    for bl in (1, 3):
        be = _boundary_2d(zs == bl)
        rgb[be] = 0.3 * rgb[be] + 0.7 * np.array(tissue_rgb[bl], dtype=np.float32)
    for cl in (2, 4):
        m = zs == cl
        rgb[m] = 0.42 * rgb[m] + 0.58 * np.array(tissue_rgb[cl], dtype=np.float32)
    gap = np.isin(zw, [2, 4]) & ~np.isin(zs, [2, 4])
    rgb[gap] = 0.38 * rgb[gap] + 0.62 * np.array([0.96, 0.12, 0.34], dtype=np.float32)
    ax_m.imshow(np.clip(rgb, 0, 1), origin="lower", aspect="equal", interpolation="bilinear")
    if np.any(zw == 2):
        ax_m.contour((zw == 2).astype(float), levels=[0.5], colors=[c_prior], linewidths=1.15, linestyles="--", origin="lower")
    if np.any(zw == 4):
        ax_m.contour((zw == 4).astype(float), levels=[0.5], colors=["#FDE047"], linewidths=1.0, linestyles="--", origin="lower")
    ax_m.set_xticks([])
    ax_m.set_yticks([])
    ax.text(0.184, 0.527, "青色虚线：健康模板先验  ·  绯红色：全层缺损区 (dAB)",
            color=c_muted, fontsize=5.9, ha="center", va="center", zorder=4)

    # Panel 2: 3D Femoral & Tibial VTP Surface Thickness + dAB
    ax.add_patch(
        FancyBboxPatch((0.350, 0.515), 0.312, 0.224,
                       boxstyle="round,pad=0.0,rounding_size=0.006",
                       facecolor="#FFFFFF", edgecolor=c_border, lw=0.8, zorder=2)
    )
    ax.text(0.506, 0.728, "三维软骨厚度 (ThCtAB) 与裸露骨 (dAB) 映射",
            color=c_text, fontsize=7.5, fontweight="bold", ha="center", va="center", zorder=3)
    has_vtp = (
        femur_vtp is not None and Path(femur_vtp).is_file()
        and tibia_vtp is not None and Path(tibia_vtp).is_file()
    )
    if has_vtp:
        f_pts, f_faces, f_th, f_cov = _load_vtp_assessed_surface(femur_vtp)  # type: ignore[arg-type]
        t_pts, t_faces, t_th, t_cov = _load_vtp_assessed_surface(tibia_vtp)  # type: ignore[arg-type]
        ax_fc = fig.add_axes([0.366, 0.614, 0.280, 0.102], zorder=5)
        ax_fc.set_facecolor("none")
        (fx0, fx1), (fy0, fy1) = _render_vtp_surface(ax_fc, f_pts, f_faces, f_th, f_cov, "inferior", c_denuded)
        ax_fc.set_xlim(fx0 - 3, fx1 + 3)
        ax_fc.set_ylim(fy0 - 3, fy1 + 3)
        ax_fc.set_aspect("equal")
        ax_fc.axis("off")

        ax_tc = fig.add_axes([0.366, 0.542, 0.280, 0.068], zorder=5)
        ax_tc.set_facecolor("none")
        (tx0, tx1), (ty0, ty1) = _render_vtp_surface(ax_tc, t_pts, t_faces, t_th, t_cov, "superior", c_denuded)
        ax_tc.set_xlim(tx0 - 3, tx1 + 3)
        ax_tc.set_ylim(ty0 - 3, ty1 + 3)
        ax_tc.set_aspect("equal")
        ax_tc.axis("off")

        ax_cb = fig.add_axes([0.392, 0.526, 0.155, 0.009], zorder=6)
        sm = plt.cm.ScalarMappable(cmap=plt.get_cmap("viridis"), norm=Normalize(0.0, 4.5))
        cb = fig.colorbar(sm, cax=ax_cb, orientation="horizontal", ticks=[0, 2.25, 4.5])
        cb.ax.tick_params(labelsize=5.7, length=1.8, pad=1.0, colors=c_muted)
        ax.text(0.558, 0.530, "mm  |  ", color=c_muted, fontsize=5.9, ha="left", va="center", zorder=6)
        ax.text(0.596, 0.530, "■ 裸露 dAB", color=c_denuded, fontsize=6.0, fontweight="bold", ha="left", va="center", zorder=6)
    else:
        ax.text(0.506, 0.620, "未提供 VTP 表面网格\n（运行 morphology_gpu.py 时\n启用 --export-coverage-surfaces）",
                color=c_muted, fontsize=6.4, ha="center", va="center", zorder=4, linespacing=1.4)

    # Panel 3: 4-Compartment Radar vs Healthy KL=0 Reference
    ax.add_patch(
        FancyBboxPatch((0.675, 0.515), 0.293, 0.224,
                       boxstyle="round,pad=0.0,rounding_size=0.006",
                       facecolor=c_card, edgecolor=c_border, lw=0.8, zorder=2)
    )
    ax.text(0.822, 0.728, "四间室软骨厚度雷达图（对比 KL-0 参考）",
            color=c_text, fontsize=7.5, fontweight="bold", ha="center", va="center", zorder=3)
    ref_comp = HEALTHY_REFERENCE["compartment_mean_th_mm"]
    comp_labels = ["内侧股骨", "外侧股骨", "内侧胫骨", "外侧胫骨"]
    comp_keys = ["MFC", "LFC", "MTC", "LTC"]
    cur_vals = [float(summary["compartment_mean_th"].get(k) or 0.0) for k in comp_keys]
    ref_vals = [float(ref_comp[k]) for k in comp_keys]

    angles = np.linspace(0, 2 * np.pi, 4, endpoint=False).tolist()
    angles += angles[:1]
    ax_rad = fig.add_axes([0.722, 0.558, 0.200, 0.132], polar=True, zorder=5)
    ax_rad.set_facecolor("#FFFFFF")
    ax_rad.plot(angles, ref_vals + ref_vals[:1], color=c_teal, lw=1.5, ls="--", label="健康参考 (KL-0)")
    ax_rad.fill(angles, ref_vals + ref_vals[:1], color=c_teal, alpha=0.10)
    line_col = c_red if risk["level"] == "high" else (c_amber if risk["level"] == "moderate" else c_blue)
    ax_rad.plot(angles, cur_vals + cur_vals[:1], color=line_col, lw=2.0, label="当前病例")
    ax_rad.fill(angles, cur_vals + cur_vals[:1], color=line_col, alpha=0.18)
    ax_rad.set_xticks(angles[:-1])
    ax_rad.set_xticklabels(comp_labels, fontsize=5.9, fontweight="bold", color=c_text)
    ax_rad.tick_params(axis="x", pad=2.5)
    ax_rad.set_ylim(0, 4.0)
    ax_rad.set_yticks([1, 2, 3, 4])
    ax_rad.tick_params(axis="y", labelsize=5.4, colors=c_muted)
    ax_rad.grid(color="#CBD5E1", lw=0.6)
    ax_rad.spines["polar"].set_color(c_border)
    ax_rad.legend(loc="lower center", bbox_to_anchor=(0.5, -0.28), ncol=2, frameon=False, fontsize=5.8)

    # 5. Side-by-side 20-ROI Quantitative Table
    ax.text(0.032, 0.494,
            "二、20 软骨亚区定量指标明细表（绿色：正常  ·  橙色：轻中度缺损 FCL 5–20%  ·  红色：重度缺损 FCL ≥ 20%）",
            color=c_navy, fontsize=8.8, fontweight="bold", ha="left", va="center")
    ax.plot([0.032, 0.968], [0.483, 0.483], color=c_blue, lw=1.0)

    def draw_subtable(x0: float, y_top: float, width: float, rois_list: Sequence[str], title_sub: str) -> None:
        rh = 0.0255
        ax.add_patch(
            FancyBboxPatch((x0, y_top - rh), width, rh, boxstyle="square,pad=0.0",
                           facecolor=c_navy, edgecolor="none", zorder=3)
        )
        cols_x = [x0 + 0.008, x0 + 0.175, x0 + 0.244, x0 + 0.313, x0 + 0.386]
        headers = [title_sub, "FCL (%)", "厚度(mm)", "面积(mm²)", "体积(mm³)"]
        for cx_t, htxt in zip(cols_x, headers):
            ax.text(cx_t, y_top - rh / 2, htxt, color="#FFFFFF", fontsize=6.2, fontweight="bold", ha="left", va="center", zorder=4)
        for idx_r, rname in enumerate(rois_list):
            ry = y_top - (idx_r + 2) * rh
            rv = regions.get(rname) or {}
            fv = _clean_float(rv.get("FCL"))
            tv = _clean_float(rv.get("Mean Thickness"))
            av = _clean_float(rv.get("Surface Area"))
            vv = _clean_float(rv.get("Volume"))
            if fv is not None and fv >= 20.0:
                bg, fcol = "#FFE4E6", c_red
            elif fv is not None and fv >= 5.0:
                bg, fcol = "#FEF3C7", c_amber
            else:
                bg = "#FFFFFF" if idx_r % 2 == 0 else "#F8FAFC"
                fcol = c_teal
            ax.add_patch(
                FancyBboxPatch((x0, ry), width, rh, boxstyle="square,pad=0.0",
                               facecolor=bg, edgecolor="#E2E8F0", lw=0.45, zorder=2)
            )
            ax.text(cols_x[0], ry + rh / 2, roi_zh(rname), color=c_text, fontsize=6.2, fontweight="bold", ha="left", va="center", zorder=3)
            ax.text(cols_x[1], ry + rh / 2, f"{fv:.1f}%" if fv is not None else "—", color=fcol, fontsize=6.2, fontweight="bold", ha="left", va="center", zorder=3)
            ax.text(cols_x[2], ry + rh / 2, f"{tv:.2f}" if tv is not None else "—", color=c_text, fontsize=6.2, ha="left", va="center", zorder=3)
            ax.text(cols_x[3], ry + rh / 2, f"{av:.1f}" if av is not None else "—", color=c_text, fontsize=6.2, ha="left", va="center", zorder=3)
            ax.text(cols_x[4], ry + rh / 2, f"{vv:.1f}" if vv is not None else "—", color=c_text, fontsize=6.2, ha="left", va="center", zorder=3)

    draw_subtable(0.032, 0.476, 0.460, MFC + LFC, "股骨软骨亚区")
    draw_subtable(0.508, 0.476, 0.460, MTC + LTC, "胫骨软骨亚区")

    # 6. Structured Quantitative Summary
    ax.text(0.032, 0.175, "三、自动化结构定量摘要与科研参考提示",
            color=c_navy, fontsize=9.1, fontweight="bold", ha="left", va="center")
    ax.plot([0.032, 0.968], [0.164, 0.164], color=c_blue, lw=1.0)
    ax.add_patch(
        FancyBboxPatch((0.032, 0.056), 0.936, 0.100,
                       boxstyle="round,pad=0.0,rounding_size=0.006",
                       facecolor=c_card, edgecolor=c_border, lw=0.85, zorder=2)
    )

    fcl_sorted = sorted(
        [(r, float(regions[r]["FCL"])) for r in ROIS if regions.get(r) and regions[r].get("FCL") is not None],
        key=lambda kv: kv[1],
        reverse=True,
    )
    top3 = [f"{roi_zh(k)} ({v:.1f}%)" for k, v in fcl_sorted[:3] if v > 0.5]
    top3_str = "、".join(top3) if top3 else "各亚区均未见明显全层软骨缺损（FCL < 0.5%）"

    if femur_dice is not None and _clean_float(qc.get("tibia_dice")) is not None and union_assd is not None:
        qc_line = (
            f"1. 影像配准质控：纯骨骼驱动 uniGradICON 配准{'通过' if qc_ok else '需复核'}"
            f"（股骨 Dice={femur_dice:.3f}，胫骨 Dice={float(qc['tibia_dice']):.3f}，联合 ASSD={union_assd:.2f} mm）。"
        )
    else:
        qc_line = "1. 影像配准质控：纯骨骼驱动 uniGradICON 配准完成（未附带完整 QC 文件）。"

    grad_desc = (
        f"内侧胫骨/股骨中央-边缘梯度为 {g_cmtc:+.2f} / {g_ccmfc:+.2f} mm，"
        f"股骨空间变异系数 CV={cv_fc:.3f}。"
        if g_cmtc is not None and g_ccmfc is not None and cv_fc is not None
        else "部分空间派生指标不可计算。"
    )
    if kl is not None:
        top_drv = "、".join(item["label"] for item in (kl.get("top_contributors") or [])[:2])
        line4 = (
            f"4. AI 推断 KL 分级：预测 KL-{kl['predicted_kl']}（期望 {kl['expected_kl']:.2f}，"
            f"P(KL≥2)={kl['prob_kl_ge2']*100:.0f}%，P(KL≥3)={kl['prob_kl_ge3']*100:.0f}%）；"
            f"主驱动：{top_drv}。"
        )
    else:
        reasons_str = "；".join(risk["reasons"])
        line4 = f"4. 综合量化提示：结构评估为【{risk['label']}】（依据：{reasons_str}）。"
    lines = [
        qc_line,
        f"2. 全层缺损定位（FCL）：主要受累亚区为 {top3_str}；共 {n_fcl_ge5}/20 个亚区 FCL ≥ 5%。",
        f"3. 空间退变特征：{grad_desc}",
        line4,
    ]
    for idx_l, txt in enumerate(lines):
        ax.text(0.046, 0.140 - idx_l * 0.022, txt, color=c_text, fontsize=6.9, ha="left", va="center", zorder=3)

    # 7. Footer Disclaimer
    ax.plot([0.032, 0.968], [0.042, 0.042], color=c_border, lw=0.6)
    ax.text(0.032, 0.026,
            "声明：本报告由 Knee-MRI-Analysis-System 全自动科研算法生成，仅用于科研教学与方法学展示，不作为临床医疗诊断依据。",
            color=c_muted, fontsize=6.4, ha="left", va="center")
    ax.text(0.968, 0.026, "Page 1 / 1", color=c_muted, fontsize=6.4, ha="right", va="center")

    def _save_atomic(path: Path | str, **kwargs: Any) -> None:
        dst = Path(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=str(dst.parent), suffix=dst.suffix)
        os.close(fd)
        try:
            fig.savefig(tmp_name, facecolor=c_bg, **kwargs)
            os.replace(tmp_name, dst)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    _save_atomic(out_pdf)
    if out_png is not None:
        _save_atomic(out_png, dpi=250)
    plt.close(fig)
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Generate a generic A4 quantitative knee MRI report")
    ap.add_argument("--image", required=True)
    ap.add_argument("--seg", required=True)
    ap.add_argument("--warped-seg", required=True)
    ap.add_argument("--morph-csv", required=True)
    ap.add_argument("--out-pdf", required=True)
    ap.add_argument("--out-png")
    ap.add_argument("--compartments-csv")
    ap.add_argument("--areas-csv")
    ap.add_argument("--qc-json")
    ap.add_argument("--femur-vtp")
    ap.add_argument("--tibia-vtp")
    ap.add_argument("--case-id", default="case")
    ap.add_argument("--knee-side", default="right", choices=["left", "right"])
    ap.add_argument("--seg-mode")
    args = ap.parse_args(argv)
    generate_clinical_report(
        args.image,
        args.seg,
        args.warped_seg,
        args.morph_csv,
        args.out_pdf,
        args.out_png,
        compartments_csv=args.compartments_csv,
        areas_csv=args.areas_csv,
        qc_json=args.qc_json,
        femur_vtp=args.femur_vtp,
        tibia_vtp=args.tibia_vtp,
        case_id=args.case_id,
        knee_side=args.knee_side,
        seg_mode=args.seg_mode,
    )
    print(f"Saved report PDF: {args.out_pdf}")
    if args.out_png:
        print(f"Saved report PNG: {args.out_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
