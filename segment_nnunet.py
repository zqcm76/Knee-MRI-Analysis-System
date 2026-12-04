#!/usr/bin/env python3
"""nnU-Net v2 CLI inference and probability-ensemble runner for knee MRI segmentation.

Supports direct CLI invocation of nnU-Net v2 configurations:
  - 2d
  - 3d_fullres
  - 3d_lowres
  - 3d_cascade_fullres (automatically runs 3d_lowres first unless
    --prev-stage-predictions is supplied)

Defaults to `-f all` and supports single-configuration inference as well as
memory- and disk-safe per-case probability ensembling across multiple
configurations (deleting temporary .npz/.pkl probability maps immediately after
each case completes).
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Sequence


SUPPORTED_CONFIGS = ("2d", "3d_fullres", "3d_lowres", "3d_cascade_fullres")


def recreate_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def require_cli(name: str, dry_run: bool = False) -> None:
    if dry_run:
        return
    if shutil.which(name) is None:
        raise RuntimeError(
            f"'{name}' was not found in PATH. Install nnU-Net v2 (`pip install nnunetv2`) "
            "and activate the corresponding environment."
        )


def run_cmd(cmd: Sequence[object], *, env: Optional[dict] = None, dry_run: bool = False) -> None:
    text = [str(x) for x in cmd]
    print("+", " ".join(text), flush=True)
    if dry_run:
        return
    subprocess.run(text, check=True, env=env)


def build_predict_cmd(
    *,
    input_dir: Path,
    output_dir: Path,
    dataset: str,
    config: str,
    folds: Sequence[str],
    trainer: str,
    plans: str,
    checkpoint: str,
    device: str,
    save_probabilities: bool,
    prev_stage_predictions: Optional[Path] = None,
    disable_tta: bool = False,
) -> List[str]:
    cmd = [
        "nnUNetv2_predict",
        "-i", str(input_dir),
        "-o", str(output_dir),
        "-d", str(dataset),
        "-c", str(config),
        "-f", *[str(f) for f in folds],
        "-tr", str(trainer),
        "-p", str(plans),
        "-chk", str(checkpoint),
        "-device", str(device),
    ]
    if prev_stage_predictions is not None:
        cmd.extend(["-prev_stage_predictions", str(prev_stage_predictions)])
    if save_probabilities:
        cmd.append("--save_probabilities")
    if disable_tta:
        cmd.append("--disable_tta")
    return cmd


def discover_cases(input_dir: Path) -> Dict[str, List[Path]]:
    """Group nnU-Net v2 input files (*_0000.nii.gz, *_0001.nii.gz, ...) by case ID."""
    files = sorted(input_dir.glob("*_0000.nii.gz"))
    if not files:
        files = sorted(input_dir.glob("*_0000.nii"))
    if not files:
        raise FileNotFoundError(
            f"No nnU-Net v2 input volumes (*_0000.nii.gz or *_0000.nii) found in {input_dir}"
        )

    cases: Dict[str, List[Path]] = {}
    for first_mod in files:
        name = first_mod.name
        if name.endswith("_0000.nii.gz"):
            case_id = name[:-len("_0000.nii.gz")]
            ext = ".nii.gz"
        else:
            case_id = name[:-len("_0000.nii")]
            ext = ".nii"
        mods = sorted(input_dir.glob(f"{case_id}_[0-9][0-9][0-9][0-9]{ext}"))
        cases[case_id] = mods if mods else [first_mod]
    return cases


def build_env(args: argparse.Namespace) -> dict:
    env = os.environ.copy()
    if args.nnunet_raw:
        env["nnUNet_raw"] = str(Path(args.nnunet_raw).resolve())
    if args.nnunet_preprocessed:
        env["nnUNet_preprocessed"] = str(Path(args.nnunet_preprocessed).resolve())
    if args.nnunet_results:
        env["nnUNet_results"] = str(Path(args.nnunet_results).resolve())
    if args.cuda_visible_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(args.cuda_visible_devices)
    return env


def run_single_config_batch(args: argparse.Namespace, config: str, env: dict) -> None:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    prev_dir: Optional[Path] = Path(args.prev_stage_predictions) if args.prev_stage_predictions else None
    if config == "3d_cascade_fullres" and prev_dir is None:
        prev_dir = out_dir / "_stage_3d_lowres"
        prev_dir.mkdir(parents=True, exist_ok=True)
        cmd_lowres = build_predict_cmd(
            input_dir=Path(args.input_dir),
            output_dir=prev_dir,
            dataset=args.dataset,
            config="3d_lowres",
            folds=args.folds,
            trainer=args.trainer,
            plans=args.plans,
            checkpoint=args.checkpoint,
            device=args.device,
            save_probabilities=False,
            disable_tta=args.disable_tta,
        )
        run_cmd(cmd_lowres, env=env, dry_run=args.dry_run)

    cmd = build_predict_cmd(
        input_dir=Path(args.input_dir),
        output_dir=out_dir,
        dataset=args.dataset,
        config=config,
        folds=args.folds,
        trainer=args.trainer,
        plans=args.plans,
        checkpoint=args.checkpoint,
        device=args.device,
        save_probabilities=args.save_probabilities,
        prev_stage_predictions=prev_dir if config == "3d_cascade_fullres" else None,
        disable_tta=args.disable_tta,
    )
    run_cmd(cmd, env=env, dry_run=args.dry_run)


def run_per_case_ensemble(args: argparse.Namespace, configs: Sequence[str], env: dict) -> None:
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cases = discover_cases(input_dir)
    tmp_root = Path(args.tmp_dir) if args.tmp_dir else (output_dir / "_tmp_ensemble")
    tmp_input = tmp_root / "input"
    tmp_lowres = tmp_root / "3d_lowres_stage"

    indiv_dirs: Dict[str, Path] = {}
    if args.keep_individual:
        for cfg in configs:
            d = output_dir / f"pred_{cfg}"
            d.mkdir(parents=True, exist_ok=True)
            indiv_dirs[cfg] = d

    print(f"Found {len(cases)} case(s) for ensemble across configs: {', '.join(configs)}")

    for idx, (case_id, mod_files) in enumerate(cases.items(), start=1):
        final_seg = output_dir / f"{case_id}.nii.gz"
        if final_seg.exists() and not args.force:
            print(f"[{idx}/{len(cases)}] SKIP {case_id}: {final_seg} already exists")
            continue

        print(f"\n[{idx}/{len(cases)}] Processing {case_id}")
        if not args.dry_run:
            recreate_dir(tmp_input)
            for src in mod_files:
                link_or_copy(src, tmp_input / src.name)

        prob_dirs: List[Path] = []
        lowres_dir_for_cascade: Optional[Path] = (
            Path(args.prev_stage_predictions) if args.prev_stage_predictions else None
        )

        # If 3d_cascade_fullres is requested without precomputed 3d_lowres predictions,
        # run 3d_lowres first for this case.
        if "3d_cascade_fullres" in configs and lowres_dir_for_cascade is None:
            if "3d_lowres" in configs:
                lowres_dir_for_cascade = tmp_root / "prob_3d_lowres"
            else:
                lowres_dir_for_cascade = tmp_lowres
                if not args.dry_run:
                    recreate_dir(lowres_dir_for_cascade)
                cmd_lr = build_predict_cmd(
                    input_dir=tmp_input,
                    output_dir=lowres_dir_for_cascade,
                    dataset=args.dataset,
                    config="3d_lowres",
                    folds=args.folds,
                    trainer=args.trainer,
                    plans=args.plans,
                    checkpoint=args.checkpoint,
                    device=args.device,
                    save_probabilities=False,
                    disable_tta=args.disable_tta,
                )
                run_cmd(cmd_lr, env=env, dry_run=args.dry_run)

        # Ensure 3d_lowres runs before 3d_cascade_fullres if both are in configs
        ordered_configs = sorted(
            configs, key=lambda c: 0 if c == "3d_lowres" else (2 if c == "3d_cascade_fullres" else 1)
        )

        for cfg in ordered_configs:
            cfg_tmp = tmp_root / f"prob_{cfg}"
            if not args.dry_run:
                recreate_dir(cfg_tmp)
            cmd = build_predict_cmd(
                input_dir=tmp_input,
                output_dir=cfg_tmp,
                dataset=args.dataset,
                config=cfg,
                folds=args.folds,
                trainer=args.trainer,
                plans=args.plans,
                checkpoint=args.checkpoint,
                device=args.device,
                save_probabilities=True,
                prev_stage_predictions=lowres_dir_for_cascade if cfg == "3d_cascade_fullres" else None,
                disable_tta=args.disable_tta,
            )
            run_cmd(cmd, env=env, dry_run=args.dry_run)
            prob_dirs.append(cfg_tmp)

            if args.keep_individual and not args.dry_run:
                indiv_seg = cfg_tmp / f"{case_id}.nii.gz"
                if indiv_seg.exists():
                    shutil.copy2(indiv_seg, indiv_dirs[cfg] / f"{case_id}.nii.gz")

        cmd_ens = [
            "nnUNetv2_ensemble",
            "-i", *[str(d) for d in prob_dirs],
            "-o", str(output_dir),
            "-np", str(args.ensemble_workers),
        ]
        run_cmd(cmd_ens, env=env, dry_run=args.dry_run)

        if not args.dry_run:
            if not final_seg.exists():
                raise RuntimeError(
                    f"Ensemble output missing for {case_id}: {final_seg}. "
                    f"Temporary files kept at {tmp_root}."
                )
            for d in prob_dirs:
                recreate_dir(d)
            recreate_dir(tmp_input)
            if tmp_lowres.exists():
                recreate_dir(tmp_lowres)

    if not args.dry_run and tmp_root.exists():
        shutil.rmtree(tmp_root, ignore_errors=True)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="nnU-Net v2 knee MRI segmentation (2d, 3d_fullres, 3d_cascade_fullres) and ensembling"
    )
    ap.add_argument("-i", "--input-dir", required=True, type=Path, help="directory with *_0000.nii.gz input images")
    ap.add_argument("-o", "--output-dir", required=True, type=Path, help="output segmentation directory")
    ap.add_argument("-d", "--dataset", default="1", help="nnU-Net v2 dataset ID or name (default: 1)")
    ap.add_argument(
        "-c", "--configs", nargs="+", default=["2d", "3d_fullres"], choices=SUPPORTED_CONFIGS,
        help="one or more nnU-Net v2 configurations (default: 2d 3d_fullres)",
    )
    ap.add_argument(
        "-f", "--folds", nargs="+", default=["all"],
        help="fold(s) passed to nnUNetv2_predict (default: all)",
    )
    ap.add_argument("--ensemble", action="store_true", help="ensemble probabilities across multiple --configs")
    ap.add_argument(
        "--keep-individual", action="store_true",
        help="when using --ensemble, also save per-configuration .nii.gz masks under output_dir/pred_<config>",
    )
    ap.add_argument("--prev-stage-predictions", type=Path, help="optional precomputed 3d_lowres directory for 3d_cascade_fullres")
    ap.add_argument("--trainer", default="nnUNetTrainer", help="nnU-Net v2 trainer class (default: nnUNetTrainer)")
    ap.add_argument("--plans", default="nnUNetPlans", help="nnU-Net v2 plans identifier (default: nnUNetPlans)")
    ap.add_argument("--checkpoint", default="checkpoint_final.pth", help="checkpoint filename (default: checkpoint_final.pth)")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu", "mps"], help="inference device (default: cuda)")
    ap.add_argument("--cuda-visible-devices", help="optional CUDA_VISIBLE_DEVICES value, e.g. 0")
    ap.add_argument("--nnunet-raw", type=Path, help="override nnUNet_raw environment variable")
    ap.add_argument("--nnunet-preprocessed", type=Path, help="override nnUNet_preprocessed environment variable")
    ap.add_argument("--nnunet-results", type=Path, help="override nnUNet_results environment variable")
    ap.add_argument("--save-probabilities", action="store_true", help="save .npz probabilities in single-config mode")
    ap.add_argument("--disable-tta", action="store_true", help="disable test-time augmentation (--disable_tta)")
    ap.add_argument("--ensemble-workers", type=int, default=1, help="processes for nnUNetv2_ensemble (-np, default: 1)")
    ap.add_argument("--tmp-dir", type=Path, help="temporary folder for per-case ensemble probabilities")
    ap.add_argument("--force", action="store_true", help="overwrite existing case outputs in ensemble mode")
    ap.add_argument("--dry-run", action="store_true", help="print nnU-Net CLI commands without executing")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    # Deduplicate configs preserving user order
    configs = list(dict.fromkeys(args.configs))

    require_cli("nnUNetv2_predict", args.dry_run)
    if args.ensemble or len(configs) > 1:
        require_cli("nnUNetv2_ensemble", args.dry_run)

    env = build_env(args)

    if len(configs) == 1 and not args.ensemble:
        run_single_config_batch(args, configs[0], env)
    else:
        if len(configs) < 2:
            raise ValueError("--ensemble requires at least two configurations in --configs")
        run_per_case_ensemble(args, configs, env)

    print(f"\nSegmentation complete. Outputs written to: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
