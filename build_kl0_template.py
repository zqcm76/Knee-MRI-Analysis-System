#!/usr/bin/env python3
"""Build an iterative KL=0 healthy knee template using bone-driven uniGradICON.

Expected CSV manifest columns:
    id,image,seg,kl,knee_side

Only rows with kl == 0 are used. If both left and right knees exist, pass
--knee-side and build two separate templates rather than silently mirroring one
side.

Each iteration registers every KL=0 subject to the current template using only
femur + tibia masks to drive the registration. The full DESS image and all 5
segmentation labels are then transported to template space. DESS images are
averaged online; label probabilities are accumulated and converted to a hard
consensus segmentation. Cartilage labels are transported but NEVER used in the
registration mask.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

try:
    import nibabel as nib
except ImportError as exc:  # pragma: no cover
    raise SystemExit("nibabel is required. Install with: pip install nibabel scipy") from exc

from register_unigradicon import compute_articular_qc, compute_bone_qc, register_case, run_cmd


LABELS = (1, 2, 3, 4, 5)


def _normalize_manifest_side(value: object) -> str:
    s = str(value).strip().lower()
    if s in {"right", "r", "rt", "1", "1.0"}:
        return "right"
    if s in {"left", "l", "lt", "2", "2.0"}:
        return "left"
    return s


def read_manifest(path: Path, knee_side: Optional[str]) -> List[Dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    required = {"id", "image", "seg", "kl"}
    missing = required - set(rows[0].keys() if rows else [])
    if missing:
        raise ValueError(f"Manifest missing columns: {sorted(missing)}")

    out = []
    for r in rows:
        try:
            kl = float(str(r["kl"]).strip())
        except ValueError:
            continue
        if kl != 0:
            continue
        if knee_side is not None:
            row_side = _normalize_manifest_side(r.get("knee_side", ""))
            if row_side and row_side != _normalize_manifest_side(knee_side):
                continue
        rr = dict(r)
        base = path.parent.resolve()
        ip = Path(rr["image"]).expanduser()
        sp = Path(rr["seg"]).expanduser()
        if not ip.is_absolute():
            ip = base / ip
        if not sp.is_absolute():
            sp = base / sp
        rr["image"] = str(ip.resolve())
        rr["seg"] = str(sp.resolve())
        if not Path(rr["image"]).exists() or not Path(rr["seg"]).exists():
            raise FileNotFoundError(f"Missing files for {rr['id']}: {rr['image']} / {rr['seg']}")
        out.append(rr)
    if len(out) < 2:
        raise ValueError(f"Need at least 2 KL=0 cases, got {len(out)}")

    # If no side was specified and the manifest carries both sides, refuse to mix them.
    sides = {_normalize_manifest_side(r.get("knee_side", "")) for r in out if str(r.get("knee_side", "")).strip()}
    if knee_side is None and len(sides) > 1:
        raise ValueError(f"Manifest contains multiple knee sides {sorted(sides)}. Build one template per side.")
    return out


def get_spacing(img: "nib.Nifti1Image") -> np.ndarray:
    return np.asarray(img.header.get_zooms()[:3], dtype=np.float64)


def choose_seed(rows: List[Dict[str, str]]) -> Dict[str, str]:
    """Pick a KL=0 case nearest the median femur/tibia physical volumes."""
    feats = []
    for r in rows:
        simg = nib.load(r["seg"])
        seg = np.asarray(simg.dataobj)
        spacing = get_spacing(simg)
        vv = float(np.prod(spacing))
        femur = float(np.count_nonzero(seg == 1) * vv)
        tibia = float(np.count_nonzero(seg == 3) * vv)
        feats.append([femur, tibia])
    feats = np.asarray(feats, dtype=np.float64)
    med = np.median(feats, axis=0)
    scale = np.maximum(np.median(np.abs(feats - med), axis=0), 1.0)
    score = np.sum(((feats - med) / scale) ** 2, axis=1)
    return rows[int(np.argmin(score))]


def normalize_dess(arr: np.ndarray) -> np.ndarray:
    """99th-percentile upper clipping + [0,1] scaling matching uniGradICON MRI preprocessing."""
    x = np.asarray(arr, dtype=np.float32)
    finite = np.isfinite(x)
    if not finite.any():
        return np.zeros_like(x, dtype=np.float32)
    vals = x[finite]
    hi = float(np.percentile(vals, 99.0))
    lo = float(np.min(vals))
    if not np.isfinite(hi) or hi <= lo:
        return np.zeros_like(x, dtype=np.float32)
    y = np.clip(x, lo, hi)
    y = (y - lo) / (hi - lo)
    y[~finite] = 0
    return y.astype(np.float32, copy=False)


def save_nifti_like(data: np.ndarray, ref: "nib.Nifti1Image", out: Path, dtype) -> None:
    hdr = ref.header.copy()
    hdr.set_data_dtype(dtype)
    img = nib.Nifti1Image(data.astype(dtype, copy=False), ref.affine, header=hdr)
    img.set_qform(ref.get_qform(), int(ref.header["qform_code"]))
    img.set_sform(ref.get_sform(), int(ref.header["sform_code"]))
    nib.save(img, str(out))


def hard_consensus_from_counts(
    counts: np.ndarray,
    n: int,
    bone_threshold: float,
    cartilage_threshold: float,
) -> np.ndarray:
    """Convert 5 foreground label probabilities to a hard 0..5 segmentation.

    Thin cartilage uses a lower consensus threshold than bone structures.
    """
    probs = counts.astype(np.float32) / float(n)  # [5, X, Y, Z]
    cls0 = np.argmax(probs, axis=0)  # 0..4 -> label 1..5
    pmax = np.take_along_axis(probs, cls0[None, ...], axis=0)[0]
    label = cls0.astype(np.uint8) + 1
    threshold = np.where(np.isin(label, [1, 3]), bone_threshold, cartilage_threshold)
    label[pmax < threshold] = 0
    return label


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Build a KL=0 healthy 3D-DESS knee template with bone-driven uniGradICON")
    ap.add_argument("--manifest", required=True, type=Path, help="CSV manifest with id,image,seg,kl,knee_side")
    ap.add_argument("--out-dir", required=True, type=Path, help="output directory for template volumes and QC")
    ap.add_argument("--knee-side", choices=["left", "right"], help="required if manifest mixes left/right knees")
    ap.add_argument("--iterations", type=int, default=2, help="number of groupwise averaging iterations (default: 2)")
    ap.add_argument("--bone-dilation-mm", type=float, default=4.0, help="physical dilation around femur+tibia (mm)")
    ap.add_argument("--io-iterations", default="None", help="instance optimization steps (default: None / prediction-only)")
    ap.add_argument("--bone-threshold", type=float, default=0.50, help="consensus probability threshold for bone labels")
    ap.add_argument("--cartilage-threshold", type=float, default=0.25, help="consensus probability threshold for cartilage labels")
    ap.add_argument("--cuda-visible-devices", default="0")
    ap.add_argument("--keep-warps", action="store_true", help="keep every subject warp from every iteration")
    ap.add_argument("--keep-final-warps", action="store_true",
                    help="keep only the final iteration subject warps/transforms for template QC")
    args = ap.parse_args(argv)

    rows = read_manifest(args.manifest, args.knee_side)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    seed = choose_seed(rows)
    print(f"KL=0 cases: {len(rows)}")
    print(f"Seed: {seed['id']}")

    seed_img = nib.load(seed["image"])
    seed_seg = nib.load(seed["seg"])
    current_image = args.out_dir / "template_iter0_dess.nii.gz"
    current_seg = args.out_dir / "template_iter0_seg.nii.gz"
    save_nifti_like(normalize_dess(np.asarray(seed_img.dataobj)), seed_img, current_image, np.float32)
    save_nifti_like(np.asarray(seed_seg.dataobj).astype(np.uint8), seed_seg, current_seg, np.uint8)

    history = {
        "manifest": str(args.manifest.resolve()),
        "n_kl0": len(rows),
        "knee_side": args.knee_side,
        "seed_id": seed["id"],
        "iterations": args.iterations,
        "bone_dilation_mm": args.bone_dilation_mm,
        "io_iterations": args.io_iterations,
        "bone_threshold": args.bone_threshold,
        "cartilage_threshold": args.cartilage_threshold,
        "keep_warps": bool(args.keep_warps),
        "keep_final_warps": bool(args.keep_final_warps),
        "cases": [r["id"] for r in rows],
    }

    for it in range(1, args.iterations + 1):
        print(f"\n=== Template iteration {it}/{args.iterations} ===")
        ref = nib.load(str(current_image))
        shape = ref.shape[:3]
        mean = np.zeros(shape, dtype=np.float32)
        counts = np.zeros((5,) + tuple(shape), dtype=np.uint16)
        n = 0
        iter_qc_rows = []

        iter_dir = args.out_dir / f"iter{it}_warps"
        iter_dir.mkdir(parents=True, exist_ok=True)

        for idx, r in enumerate(rows, start=1):
            print(f"[{idx}/{len(rows)}] {r['id']}")
            case_dir = iter_dir / str(r["id"])
            case_dir.mkdir(parents=True, exist_ok=True)

            # moving=subject -> fixed=current template for groupwise averaging
            outputs = register_case(
                fixed_image=current_image,
                fixed_seg=current_seg,
                template_image=Path(r["image"]),
                template_seg=Path(r["seg"]),
                out_dir=case_dir,
                template_atlas=None,
                bone_dilation_mm=args.bone_dilation_mm,
                io_iterations=args.io_iterations,
                io_sim="lncc2",
                model="unigradicon",
                cuda_visible_devices=args.cuda_visible_devices,
                dry_run=False,
            )

            full_warped_dess = case_dir / "warped_full_dess.nii.gz"
            env = os.environ.copy()
            env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
            env["CUDA_VISIBLE_DEVICES"] = str(args.cuda_visible_devices)
            run_cmd([
                "unigradicon-warp",
                "--fixed", str(current_image),
                "--moving", str(r["image"]),
                "--transform", str(outputs["transform"]),
                "--warped_moving_out", str(full_warped_dess),
                "--linear",
            ], env=env)

            wimg = nib.load(str(full_warped_dess))
            wseg = nib.load(str(outputs["warped_template_seg"]))
            x = normalize_dess(np.asarray(wimg.dataobj))
            s = np.asarray(wseg.dataobj).astype(np.int16)
            if x.shape != shape or s.shape != shape:
                raise ValueError(f"Warp output grid mismatch for {r['id']}: {x.shape}, {s.shape}, expected {shape}")

            n += 1
            mean += (x - mean) / float(n)
            for li, lab in enumerate(LABELS):
                counts[li] += (s == lab).astype(np.uint16)

            qcr = {"id": str(r["id"]), "iteration": int(it)}
            qcr.update(compute_bone_qc(current_seg, outputs["warped_template_seg"]))
            qcr.update(compute_articular_qc(current_seg, outputs["warped_template_seg"]))
            iter_qc_rows.append(qcr)

            keep_this_warp = bool(args.keep_warps or (args.keep_final_warps and it == args.iterations))
            if not keep_this_warp:
                shutil.rmtree(case_dir)

        new_seg = hard_consensus_from_counts(
            counts, n, args.bone_threshold, args.cartilage_threshold
        )
        next_image = args.out_dir / f"template_iter{it}_dess.nii.gz"
        next_seg = args.out_dir / f"template_iter{it}_seg.nii.gz"
        save_nifti_like(mean, ref, next_image, np.float32)
        save_nifti_like(new_seg, ref, next_seg, np.uint8)

        for li, lab in enumerate(LABELS):
            prob_path = args.out_dir / f"template_iter{it}_prob_label{lab}.nii.gz"
            save_nifti_like(counts[li].astype(np.float32) / float(n), ref, prob_path, np.float32)

        qc_csv = args.out_dir / f"template_iter{it}_registration_qc.csv"
        if iter_qc_rows:
            fieldnames = list(iter_qc_rows[0].keys())
            with qc_csv.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fieldnames)
                w.writeheader()
                w.writerows(iter_qc_rows)

        current_image, current_seg = next_image, next_seg
        keep_this_iter = bool(args.keep_warps or (args.keep_final_warps and it == args.iterations))
        if not keep_this_iter:
            shutil.rmtree(iter_dir, ignore_errors=True)

    final_image = args.out_dir / "KL0_template_dess.nii.gz"
    final_seg = args.out_dir / "KL0_template_seg.nii.gz"
    shutil.copy2(current_image, final_image)
    shutil.copy2(current_seg, final_seg)
    history["final_image"] = str(final_image)
    history["final_seg"] = str(final_seg)
    (args.out_dir / "template_build.json").write_text(
        json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"\nFinal template image: {final_image}")
    print(f"Final template segmentation: {final_seg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
