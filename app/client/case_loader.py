"""Pure-Python client helpers for local/offline case loading and display formatting.

Kept strictly free of PyQt5 and VTK imports so it can be unit-tested headlessly.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

try:
    from clinical_report import ROIS, ROI_ZH_NAMES, roi_zh
except Exception:
    ROIS = [
        "aMFC", "ecMFC", "ccMFC", "icMFC", "pMFC",
        "aLFC", "ecLFC", "ccLFC", "icLFC", "pLFC",
        "aMTC", "eMTC", "pMTC", "iMTC", "cMTC",
        "aLTC", "eLTC", "pLTC", "iLTC", "cLTC",
    ]
    ROI_ZH_NAMES = {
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

    def roi_zh(code: Optional[str]) -> str:
        if not code:
            return "—"
        return ROI_ZH_NAMES.get(str(code), str(code))


def coverage_palette() -> np.ndarray:
    """Keep the three data classes, displaying only covered cartilage in green."""
    return np.array([[180, 180, 180], [45, 190, 80], [180, 180, 180]], dtype=np.uint8)


def roi20_palette() -> np.ndarray:
    """21-entry categorical palette (0=unassessed gray, 1..20=non-red anatomical ROIs)."""
    return np.array([
        [175, 178, 184],  # 0: unassessed / outside ROI
        # MFC (1..5): blues / cyans / indigo
        [56, 118, 214],   # 1: aMFC
        [72, 168, 232],   # 2: ecMFC
        [24, 200, 214],   # 3: ccMFC
        [82, 92, 206],    # 4: icMFC
        [136, 172, 236],  # 5: pMFC
        # LFC (6..10): teals / greens / mint / lime
        [26, 162, 138],   # 6: aLFC
        [56, 196, 118],   # 7: ecLFC
        [118, 216, 152],  # 8: ccLFC
        [18, 126, 116],   # 9: icLFC
        [138, 204, 72],   # 10: pLFC
        # MTC (11..15): purples / lavender / cerulean
        [118, 92, 212],   # 11: aMTC
        [156, 126, 224],  # 12: eMTC
        [78, 138, 198],   # 13: pMTC
        [94, 72, 176],    # 14: iMTC
        [132, 192, 228],  # 15: cMTC
        # LTC (16..20): muted golds / ochre / sage / sand
        [204, 172, 64],   # 16: aLTC
        [218, 198, 108],  # 17: eLTC
        [168, 186, 124],  # 18: pLTC
        [164, 142, 72],   # 19: iLTC
        [188, 214, 138],  # 20: cLTC
    ], dtype=np.uint8)


def thickness_palette_rgb(fraction: Any) -> np.ndarray:
    """Non-red sequential colormap for cartilage thickness (thin blue -> teal -> green -> thick yellow)."""
    x = np.clip(np.asarray(fraction, dtype=float), 0.0, 1.0)
    stops = np.array([
        [28, 62, 145],
        [32, 132, 182],
        [28, 178, 158],
        [104, 210, 108],
        [248, 232, 72],
    ], dtype=float)
    anchors = np.linspace(0.0, 1.0, len(stops))
    rgb = np.stack([np.interp(x, anchors, stops[:, ch]) for ch in range(3)], axis=-1)
    return np.rint(rgb).astype(np.uint8)


def fcl_severity_rgb(fraction: Any) -> np.ndarray:
    """Severity ramp for FCL 0-100%: green (0%) -> yellow-green -> amber -> orange -> crimson (100%)."""
    x = np.clip(np.asarray(fraction, dtype=float), 0.0, 1.0)
    anchors = np.array([0.0, 0.05, 0.20, 0.50, 1.0], dtype=float)
    stops = np.array([
        [45, 185, 110],
        [160, 210, 80],
        [245, 195, 55],
        [240, 115, 35],
        [215, 32, 52],
    ], dtype=float)
    rgb = np.stack([np.interp(x, anchors, stops[:, ch]) for ch in range(3)], axis=-1)
    return np.rint(rgb).astype(np.uint8)


def format_pick_readout(
    cell_id: int,
    arrays: Mapping[str, Any],
    regional_fcl: Optional[Mapping[str, Any]] = None,
) -> str:
    """Format a live mouse-hover/click readout for a picked VTP surface cell."""
    cov_arr = arrays.get("coverage_class")
    if cell_id < 0 or cov_arr is None or cell_id >= len(cov_arr):
        return "提示：悬停或点击 3D 表面查看 ROI、局部厚度与亚区 FCL"

    cov = int(cov_arr[cell_id])
    if cov == 0:
        return "未评估骨面（关节面外）"

    roi_name = "—"
    roi_arr = arrays.get("roi_id")
    if roi_arr is not None and cell_id < len(roi_arr):
        rid = int(roi_arr[cell_id])
        if rid > 0:
            entry = (regional_fcl or {}).get(str(rid))
            if isinstance(entry, Mapping) and entry.get("name"):
                roi_name = roi_zh(str(entry["name"]))
            elif 1 <= rid <= len(ROIS):
                roi_name = roi_zh(ROIS[rid - 1])
            else:
                roi_name = f"分区 {rid}"

    if cov == 2:
        status_txt = "估计全层缺损 (dAB)"
        th_txt = "0.00 mm"
    else:
        status_txt = "软骨覆盖"
        th_valid_arr = arrays.get("thickness_valid")
        th_arr = arrays.get("thickness_mm")
        if (
            th_valid_arr is not None
            and th_arr is not None
            and int(th_valid_arr[cell_id]) == 1
            and np.isfinite(float(th_arr[cell_id]))
        ):
            th_txt = f"{float(th_arr[cell_id]):.2f} mm"
        else:
            th_txt = "无效"

    fcl_txt = "—"
    fcl_valid_arr = arrays.get("fcl_valid")
    fcl_arr = arrays.get("fcl_percent")
    if (
        fcl_valid_arr is not None
        and fcl_arr is not None
        and int(fcl_valid_arr[cell_id]) == 1
        and np.isfinite(float(fcl_arr[cell_id]))
    ):
        fcl_txt = f"{float(fcl_arr[cell_id]):.1f}%"

    return f"区域：{roi_name}  |  状态：{status_txt}  |  局部厚度：{th_txt}  |  亚区 FCL：{fcl_txt}"


TISSUE_LABEL_NAMES: Dict[int, str] = {
    0: "背景/其他",
    1: "股骨 (FB)",
    2: "股骨软骨 (FC)",
    3: "胫骨 (TB)",
    4: "内侧胫骨软骨 (MTC)",
    5: "外侧胫骨软骨 (LTC)",
}


def reslice_plane_to_voxel(
    axis: str,
    u: float,
    v: float,
    current_indices: Sequence[int],
    shape: Sequence[int],
    spacing: Sequence[float],
) -> Optional[Tuple[int, int, int]]:
    """Convert a 2D reslice-plane point (u, v) into clamped voxel indices (ix, iy, iz).

    Returns ``None`` when the clicked point lies outside the image volume bounds.
    """
    if axis not in ("x", "y", "z"):
        raise ValueError(f"Unsupported slice axis: {axis}")
    sh = (int(shape[0]), int(shape[1]), int(shape[2]))
    sp = (float(spacing[0]), float(spacing[1]), float(spacing[2]))
    center = ((sh[0] // 2) * sp[0], (sh[1] // 2) * sp[1], (sh[2] // 2) * sp[2])
    ix, iy, iz = int(current_indices[0]), int(current_indices[1]), int(current_indices[2])
    if axis == "x":
        iy = int(round((center[1] + float(u)) / sp[1]))
        iz = int(round((center[2] + float(v)) / sp[2]))
    elif axis == "y":
        ix = int(round((center[0] + float(u)) / sp[0]))
        iz = int(round((center[2] + float(v)) / sp[2]))
    else:
        ix = int(round((center[0] + float(u)) / sp[0]))
        iy = int(round((center[1] + float(v)) / sp[1]))
    if not (0 <= ix < sh[0] and 0 <= iy < sh[1] and 0 <= iz < sh[2]):
        return None
    return (ix, iy, iz)


def voxel_to_reslice_plane(
    axis: str,
    indices: Sequence[int],
    shape: Sequence[int],
    spacing: Sequence[float],
) -> Tuple[float, float]:
    """Convert voxel indices (ix, iy, iz) into 2D reslice-plane coordinates (u, v)."""
    if axis not in ("x", "y", "z"):
        raise ValueError(f"Unsupported slice axis: {axis}")
    sh = (int(shape[0]), int(shape[1]), int(shape[2]))
    sp = (float(spacing[0]), float(spacing[1]), float(spacing[2]))
    center = ((sh[0] // 2) * sp[0], (sh[1] // 2) * sp[1], (sh[2] // 2) * sp[2])
    ix, iy, iz = int(indices[0]), int(indices[1]), int(indices[2])
    if axis == "x":
        return (iy * sp[1] - center[1], iz * sp[2] - center[2])
    if axis == "y":
        return (ix * sp[0] - center[0], iz * sp[2] - center[2])
    return (ix * sp[0] - center[0], iy * sp[1] - center[1])


def voxel_to_world_ras(
    indices: Sequence[int],
    affine: np.ndarray,
) -> Tuple[float, float, float]:
    """Map voxel coordinates (ix, iy, iz) to world RAS coordinates (mm)."""
    aff = np.asarray(affine, dtype=float)
    vec = np.array([float(indices[0]), float(indices[1]), float(indices[2]), 1.0], dtype=float)
    out = aff @ vec
    return (float(out[0]), float(out[1]), float(out[2]))


def world_ras_to_voxel(
    world_xyz: Sequence[float],
    affine: np.ndarray,
    shape: Sequence[int],
) -> Optional[Tuple[int, int, int]]:
    """Map world RAS coordinates (mm) to integer voxel indices, or None if out of bounds."""
    aff = np.asarray(affine, dtype=float)
    try:
        inv = np.linalg.inv(aff)
    except np.linalg.LinAlgError:
        return None
    vec = np.array([float(world_xyz[0]), float(world_xyz[1]), float(world_xyz[2]), 1.0], dtype=float)
    vox = inv @ vec
    if not np.all(np.isfinite(vox[:3])):
        return None
    ix, iy, iz = (int(round(float(vox[0]))), int(round(float(vox[1]))), int(round(float(vox[2]))))
    if not (0 <= ix < int(shape[0]) and 0 <= iy < int(shape[1]) and 0 <= iz < int(shape[2])):
        return None
    return (ix, iy, iz)


def format_cursor_readout(
    indices: Sequence[int],
    world_ras: Sequence[float],
    intensity: Optional[float] = None,
    seg_label: Optional[int] = None,
) -> str:
    """Format a compact status readout for the synchronized MPR crosshair position."""
    parts = [
        f"体素 ({int(indices[0]) + 1}, {int(indices[1]) + 1}, {int(indices[2]) + 1})",
        f"RAS ({float(world_ras[0]):.1f}, {float(world_ras[1]):.1f}, {float(world_ras[2]):.1f}) mm",
    ]
    if intensity is not None and np.isfinite(float(intensity)):
        parts.append(f"MRI 灰度 {float(intensity):.1f}")
    if seg_label is not None:
        lbl = int(seg_label)
        parts.append(f"组织 {TISSUE_LABEL_NAMES.get(lbl, f'标签 {lbl}')}")
    return "  |  ".join(parts)


def step_voxel_in_view(
    axis: str,
    direction: str,
    current_indices: Sequence[int],
    shape: Sequence[int],
    step: int = 1,
) -> Tuple[int, int, int]:
    """Step voxel indices according to a 2D slice view's orientation (ITK-SNAP convention)."""
    if axis not in ("x", "y", "z"):
        raise ValueError(f"Unsupported slice axis: {axis}")
    sh = (int(shape[0]), int(shape[1]), int(shape[2]))
    ix, iy, iz = int(current_indices[0]), int(current_indices[1]), int(current_indices[2])
    s = max(1, int(step))
    axis_dim = {"x": 0, "y": 1, "z": 2}[axis]
    # In-plane (u_dim, v_dim) matches vtk_loader.create_slice_actors direction cosines.
    u_dim, v_dim = {"x": (1, 2), "y": (0, 2), "z": (0, 1)}[axis]
    coords = [ix, iy, iz]
    if direction == "right":
        coords[u_dim] += s
    elif direction == "left":
        coords[u_dim] -= s
    elif direction == "up":
        coords[v_dim] += s
    elif direction == "down":
        coords[v_dim] -= s
    elif direction == "next":
        coords[axis_dim] += s
    elif direction == "prev":
        coords[axis_dim] -= s
    elif direction == "first":
        coords[axis_dim] = 0
    elif direction == "last":
        coords[axis_dim] = sh[axis_dim] - 1
    else:
        raise ValueError(f"Unsupported navigation direction: {direction}")
    return (
        max(0, min(sh[0] - 1, coords[0])),
        max(0, min(sh[1] - 1, coords[1])),
        max(0, min(sh[2] - 1, coords[2])),
    )


def compute_window_level(
    window: float,
    level: float,
    dx: float,
    dy: float,
    base_window: float,
) -> Tuple[float, float]:
    """Adjust MRI window/level from mouse drag (Mimics/PACS: horiz=brightness, vert=contrast)."""
    bw = max(1.0, float(base_window))
    new_level = float(level) - float(dx) * bw * 0.004
    scale = math.exp(max(-3.0, min(3.0, float(dy) * 0.008)))
    lo = max(1.0, bw * 0.02)
    hi = max(10.0, bw * 10.0)
    new_window = max(lo, min(hi, float(window) * scale))
    return (new_window, new_level)


CLINICAL_SHORTCUTS: Tuple[Tuple[str, str, str], ...] = (
    ("鼠标导航 (2D)", "左键点击 / 拖动", "十字线定位并同步三视图切片（ITK-SNAP）"),
    ("鼠标导航 (2D)", "左键双击", "最大化当前二维视图 / 恢复四视图（PACS / Mimics）"),
    ("鼠标导航 (2D)", "中键拖动 / Shift+左键", "平移当前二维视图（Mimics / ITK-SNAP）"),
    ("鼠标导航 (2D)", "右键拖动", "调节窗宽窗位：左右亮度、上下对比度（Mimics / PACS）"),
    ("鼠标导航 (2D)", "Ctrl+右键上下拖 / Ctrl+滚轮", "平滑放大 / 缩小当前视图（Mimics）"),
    ("鼠标导航 (2D)", "滚轮 / Shift+滚轮", "逐层切换切片（±1 层 / ±5 层）"),
    ("鼠标导航 (3D)", "左键拖动 / 中键拖动 / 滚轮", "旋转 / 平移 / 缩放三维模型"),
    ("鼠标导航 (3D)", "Ctrl+左键点击表面", "拾取三维点并同步三视图切片与亚区读数"),
    ("布局与视角", "Space", "最大化鼠标悬停或当前视图 / 恢复四视图（Mimics）"),
    ("布局与视角", "Esc", "恢复四视图网格布局"),
    ("布局与视角", "Ctrl+F / R", "所有视图适应窗口并重置三维视角（ITK-SNAP / VTK）"),
    ("布局与视角", "Ctrl++ / Ctrl+-", "放大 / 缩小鼠标悬停视图"),
    ("布局与视角", "Ctrl+I / Ctrl+0", "重置 MRI 窗宽窗位至默认百分位（ITK-SNAP）"),
    ("切片与十字线", "↑ ↓ ← → / Shift+方向键", "二维视图内移动十字线 ±1 / ±5 体素；三维视图旋转视角"),
    ("切片与十字线", "PgUp / PgDn / [ / ]", "前/后切换切片（Shift+PgUp/PgDn 为 ±5 层）"),
    ("切片与十字线", "Home / End", "跳转至首层 / 末层切片"),
    ("切片与十字线", "X / Shift+X", "显示 / 隐藏三视图十字线（ITK-SNAP）"),
    ("切片与十字线", "C", "将三视图居中对齐到当前十字线位置（ITK-SNAP）"),
    ("图层与透明度", "S", "显示 / 隐藏患者软骨分割叠加（ITK-SNAP）"),
    ("图层与透明度", "A / D", "降低 / 提高患者软骨分割不透明度 ±10%（ITK-SNAP）"),
    ("图层与透明度", "W", "显示 / 隐藏模板软骨参考叠加（ITK-SNAP）"),
    ("图层与透明度", "Q / E", "降低 / 提高模板软骨参考不透明度 ±10%（ITK-SNAP）"),
    ("图层与透明度", "B", "显示 / 隐藏二维骨骼配准轮廓"),
    ("三维模式与功能", "1 / 2 / 3", "切换 20 亚区 / 软骨覆盖 / 分割模型"),
    ("三维模式与功能", "Ctrl+O / Ctrl+R / F1", "打开 MRI / 查看指标报告 / 打开快捷键说明"),
)


def _first_existing(*candidates: Path) -> Optional[Path]:
    for cand in candidates:
        if cand is not None and cand.is_file() and cand.stat().st_size > 0:
            return cand
    return None


def discover_local_case_bundle(
    directory: Path | str,
    *,
    mri_path: Optional[Path | str] = None,
    seg_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Inspect a local directory and assemble a loadable offline case bundle.

    Recognizes:
      1. Server case layout (input/, segmentation/, registration/, morphometry/, case.json)
      2. Client cache layout (flat directory with segmentation.nii.gz, MorphQuant.csv, ...)
      3. Research registration layout (flat directory with warped_template_seg.nii.gz, ...)
    """
    base = Path(directory)
    if not base.is_dir():
        raise FileNotFoundError(f"目录不存在：{base}")

    meta: Dict[str, Any] = {}
    meta_file = base / "case.json"
    if meta_file.is_file():
        try:
            loaded = json.loads(meta_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                meta = loaded
        except Exception:
            meta = {}

    found_mri = Path(mri_path) if mri_path else _first_existing(
        base / "input" / "image_0000.nii.gz",
        base / "image_0000.nii.gz",
    )
    if found_mri is not None and not found_mri.is_file():
        raise FileNotFoundError(f"指定的 MRI 文件不存在：{found_mri}")

    files: Dict[str, str] = {}
    candidates_map = {
        "segmentation": (
            (Path(seg_path),) if seg_path else (
                base / "segmentation" / "image.nii.gz",
                base / "segmentation.nii.gz",
            )
        ),
        "registration": (
            base / "registration" / "warped_template_seg.nii.gz",
            base / "warped_template_seg.nii.gz",
        ),
        "qc": (
            base / "registration" / "registration_qc.json",
            base / "registration_qc.json",
        ),
        "metrics": (
            base / "morphometry" / "MorphQuant.csv",
            base / "MorphQuant.csv",
        ),
        "compartments": (
            base / "morphometry" / "MorphQuant_Compartments.csv",
            base / "MorphQuant_Compartments.csv",
        ),
        "areas": (
            base / "morphometry" / "FCL_Areas.csv",
            base / "FCL_Areas.csv",
        ),
        "metadata": (
            base / "morphometry" / "MorphQuant_meta.json",
            base / "MorphQuant_meta.json",
        ),
        "bone_coverage": (
            base / "morphometry" / "bone_coverage.vtp",
            base / "bone_coverage.vtp",
        ),
        "coverage_manifest": (
            base / "morphometry" / "coverage_manifest.json",
            base / "coverage_manifest.json",
        ),
        "femur_thickness": (
            base / "morphometry" / "femur_thickness.vtp",
            base / "femur_thickness.vtp",
        ),
        "tibia_thickness": (
            base / "morphometry" / "tibia_thickness.vtp",
            base / "tibia_thickness.vtp",
        ),
        "thickness_manifest": (
            base / "morphometry" / "thickness_manifest.json",
            base / "thickness_manifest.json",
        ),
        "report_pdf": (
            base / "morphometry" / "clinical_report.pdf",
            base / "clinical_report.pdf",
        ),
        "report_png": (
            base / "morphometry" / "clinical_report.png",
            base / "clinical_report.png",
        ),
    }

    for key, cands in candidates_map.items():
        hit = _first_existing(*cands)
        if hit is not None:
            files[key] = str(hit)

    qc = None
    if "qc" in files:
        qc = json.loads(Path(files["qc"]).read_text(encoding="utf-8"))

    summary = None
    metrics = None
    if "metrics" in files:
        from clinical_report import compute_morphometry_summary

        summary = compute_morphometry_summary(
            morph_csv=files["metrics"],
            compartments_csv=files.get("compartments"),
            areas_csv=files.get("areas"),
            qc_json=files.get("qc"),
        )
        metrics = {
            "case_id": str(meta.get("case_id") or base.name),
            "regions": summary["regions"],
            "units": summary["units"],
        }

    knee_side = meta.get("knee_side")
    if knee_side not in ("left", "right") and "metadata" in files:
        try:
            mq_meta = json.loads(Path(files["metadata"]).read_text(encoding="utf-8"))
            if mq_meta.get("knee_side") in ("left", "right"):
                knee_side = mq_meta["knee_side"]
        except Exception:
            pass
    if knee_side not in ("left", "right") and "thickness_manifest" in files:
        try:
            tm = json.loads(Path(files["thickness_manifest"]).read_text(encoding="utf-8"))
            if tm.get("knee_side") in ("left", "right"):
                knee_side = tm["knee_side"]
        except Exception:
            pass

    has_coverage = "bone_coverage" in files and "coverage_manifest" in files
    has_thickness = (
        "femur_thickness" in files
        and "tibia_thickness" in files
        and "thickness_manifest" in files
    )

    return {
        "case_id": str(meta.get("case_id") or base.name),
        "knee_side": knee_side or "right",
        "filename": str(meta.get("filename") or (found_mri.name if found_mri else base.name)),
        "mri_path": str(found_mri) if found_mri is not None else None,
        "files": files,
        "qc": qc,
        "metrics": metrics,
        "summary": summary,
        "has_coverage": has_coverage,
        "has_thickness": has_thickness,
    }
