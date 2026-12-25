import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

SERVER = Path(__file__).resolve().parent
ROOT = SERVER.parents[1]
DATA = Path(os.environ.get("KNEE_DATA_DIR", str(SERVER / "temp" / "cases"))).resolve()
TEMPLATES = Path(os.environ.get("KNEE_TEMPLATE_DIR", str(ROOT / "templates"))).resolve()

SEG_MODES = ("ensemble", "2d", "3d_fullres")
SUPPORTED_SEG_CONFIGS = ("2d", "3d_fullres")


def resolve_nnunet_results() -> Path:
    configured = os.environ.get("nnUNet_results")
    if configured:
        return Path(configured).resolve()
    local_dir = ROOT / "nnUNet_results"
    if local_dir.is_dir():
        return local_dir.resolve()
    parent_dir = ROOT.parents[1] / "nnUNet_results" if len(ROOT.parents) >= 2 else None
    if parent_dir is not None and parent_dir.is_dir():
        return parent_dir.resolve()
    return local_dir.resolve()


def _has_model_files(folder: Path) -> bool:
    return all(
        (folder / rel).is_file()
        for rel in ("dataset.json", "plans.json", "fold_all/checkpoint_final.pth")
    )


def _locate_dataset_dir(nnunet_results: Path, dataset_id: str) -> Optional[Path]:
    if not nnunet_results.is_dir():
        return None
    try:
        prefix = f"Dataset{int(dataset_id):03d}_"
    except ValueError:
        prefix = str(dataset_id)
    matches = sorted(
        p for p in nnunet_results.iterdir()
        if p.is_dir() and (p.name.startswith(prefix) or p.name == str(dataset_id))
    )
    if matches:
        return matches[0]
    fallback = nnunet_results / "Dataset001_KneeSeg"
    return fallback if fallback.is_dir() else None


def discover_segmentation_capabilities() -> Dict[str, object]:
    dataset_id = str(os.environ.get("KNEE_DATASET_ID", "1"))
    nnunet_results = resolve_nnunet_results()
    dataset_dir = _locate_dataset_dir(nnunet_results, dataset_id)
    available_configs: List[str] = []

    if dataset_dir is not None:
        for cfg in SUPPORTED_SEG_CONFIGS:
            model_dir = dataset_dir / f"nnUNetTrainer__nnUNetPlans__{cfg}"
            if _has_model_files(model_dir):
                available_configs.append(cfg)

    custom_model_dir = os.environ.get("KNEE_MODEL_DIR")
    if custom_model_dir:
        cm_path = Path(custom_model_dir)
        if not cm_path.is_absolute():
            cm_path = ROOT / cm_path
        if _has_model_files(cm_path):
            inferred = "3d_fullres" if "3d_fullres" in cm_path.name else "2d"
            if inferred not in available_configs:
                available_configs.append(inferred)

    available_configs = [c for c in SUPPORTED_SEG_CONFIGS if c in available_configs]
    if "2d" in available_configs and "3d_fullres" in available_configs:
        available_modes = ["ensemble", "2d", "3d_fullres"]
        default_mode: Optional[str] = "ensemble"
    elif "2d" in available_configs:
        available_modes = ["2d"]
        default_mode = "2d"
    elif "3d_fullres" in available_configs:
        available_modes = ["3d_fullres"]
        default_mode = "3d_fullres"
    else:
        available_modes = []
        default_mode = None

    return {
        "nnunet_results": str(nnunet_results),
        "dataset_id": dataset_id,
        "available_configs": available_configs,
        "available_modes": available_modes,
        "default_mode": default_mode,
    }


def discover_available_templates() -> List[str]:
    available: List[str] = []
    for side, folder_name in (("right", "KL0_R"), ("left", "KL0_L")):
        tdir = TEMPLATES / folder_name
        if (tdir / "KL0_template_dess.nii.gz").is_file() and (
            tdir / "KL0_template_seg.nii.gz"
        ).is_file():
            available.append(side)
    return available


def _cuda_info() -> tuple[str, Optional[str], Optional[float]]:
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            mem_gb = round(float(props.total_memory) / (1024 ** 3), 2)
            return "cuda", str(props.name), mem_gb
    except Exception:
        pass
    return "cpu", None, None


def _reg_extra_paths(env_dir: Path) -> List[str]:
    candidates = (
        [env_dir, env_dir / "Scripts", env_dir / "Library" / "bin"]
        if os.name == "nt"
        else [env_dir / "bin"]
    )
    return [str(p) for p in candidates if p.is_dir()]


def _env_python_for_dir(env_dir: Path) -> str:
    py_candidate = env_dir / ("python.exe" if os.name == "nt" else "bin/python")
    return str(py_candidate) if py_candidate.is_file() else sys.executable


def _env_reg_cli(env_dir: Path) -> Optional[Path]:
    cli = env_dir / (
        "Scripts/unigradicon-register.exe" if os.name == "nt" else "bin/unigradicon-register"
    )
    return cli if cli.is_file() else None


def _candidate_conda_envs_dirs() -> List[Path]:
    roots: List[Path] = []
    exe_path = Path(sys.executable).resolve()
    if exe_path.parent.name.lower() == "envs":
        roots.append(exe_path.parent)
    for ancestor in exe_path.parents:
        if ancestor.name.lower() == "envs":
            roots.append(ancestor)
            break
    home = Path.home()
    roots.extend(
        [
            Path(r"D:\Anaconda\envs"),
            Path(r"D:\Miniconda3\envs"),
            home / "anaconda3" / "envs",
            home / "miniconda3" / "envs",
        ]
    )
    seen: set[str] = set()
    unique: List[Path] = []
    for root in roots:
        key = str(root).lower()
        if key not in seen and root.is_dir():
            seen.add(key)
            unique.append(root)
    return unique


def discover_registration_env() -> Dict[str, Any]:
    """Locate the Python interpreter and CLI directory providing unigradicon-register."""
    override = os.environ.get("KNEE_REG_PYTHON")
    if override:
        override_path = Path(override).expanduser()
        if override_path.is_file():
            env_dir = (
                override_path.parent.parent
                if override_path.parent.name.lower() == "bin"
                else override_path.parent
            )
            cli = _env_reg_cli(env_dir)
            if cli is not None:
                return {
                    "ready": True,
                    "python": str(override_path),
                    "cli": str(cli),
                    "extra_paths": _reg_extra_paths(env_dir),
                }
            which_cli = shutil.which(
                "unigradicon-register", path=os.pathsep.join(_reg_extra_paths(env_dir))
            )
            return {
                "ready": which_cli is not None,
                "python": str(override_path),
                "cli": which_cli,
                "extra_paths": _reg_extra_paths(env_dir),
            }

    local_cli = shutil.which("unigradicon-register", path=_augmented_env()["PATH"])
    if local_cli:
        cli_path = Path(local_cli).resolve()
        env_dir = (
            cli_path.parent.parent
            if cli_path.parent.name.lower() in ("scripts", "bin")
            else cli_path.parent
        )
        return {
            "ready": True,
            "python": sys.executable,
            "cli": str(cli_path),
            "extra_paths": _reg_extra_paths(env_dir),
        }

    preferred = ("GradICON", "unigradicon", "gradicon")
    for envs_root in _candidate_conda_envs_dirs():
        ordered: List[Path] = []
        seen_names: set[str] = set()
        for name in preferred:
            cand = envs_root / name
            if cand.is_dir():
                ordered.append(cand)
                seen_names.add(name.lower())
        for child in sorted(envs_root.iterdir()):
            if child.is_dir() and child.name.lower() not in seen_names:
                ordered.append(child)
        for env_dir in ordered:
            cli = _env_reg_cli(env_dir)
            if cli is not None:
                return {
                    "ready": True,
                    "python": _env_python_for_dir(env_dir),
                    "cli": str(cli),
                    "extra_paths": _reg_extra_paths(env_dir),
                }

    return {"ready": False, "python": None, "cli": None, "extra_paths": []}


def get_health_info() -> Dict[str, object]:
    device, gpu_name, gpu_mem_gb = _cuda_info()
    reg_env = discover_registration_env()
    return {
        "status": "ok",
        "device": device,
        "gpu_name": gpu_name,
        "gpu_memory_gb": gpu_mem_gb,
        "available_templates": discover_available_templates(),
        "segmentation": discover_segmentation_capabilities(),
        "registration_ready": reg_env["ready"],
        "registration_python": reg_env["python"],
    }


def validate_stage_prerequisites(
    knee_side: str,
    stages: Sequence[str],
    seg_mode: Optional[str] = None,
) -> str:
    caps = discover_segmentation_capabilities()
    available_modes = list(caps["available_modes"])  # type: ignore[arg-type]
    default_mode = caps["default_mode"]
    resolved_mode = seg_mode or (str(default_mode) if default_mode else "2d")

    if resolved_mode not in SEG_MODES:
        raise ValueError(f"不支持的分割模式：{resolved_mode}（可选：{', '.join(SEG_MODES)}）")

    if "segmentation" in stages:
        if not available_modes:
            raise ValueError(
                f"服务器未检测到可用 nnU-Net 模型权重（目录：{caps['nnunet_results']}）"
            )
        if resolved_mode not in available_modes:
            raise ValueError(
                f"分割模式 '{resolved_mode}' 不可用；当前可用：{', '.join(available_modes)}"
            )

    if "registration" in stages:
        available_templates = discover_available_templates()
        if knee_side not in available_templates:
            side_cn = "右膝" if knee_side == "right" else "左膝"
            raise ValueError(
                f"服务器未配置{side_cn}健康模板（当前可用：{', '.join(available_templates) or '无'}）"
            )

    return resolved_mode


def _augmented_env(
    extra_env: Optional[Dict[str, str]] = None,
    prepend_paths: Optional[Sequence[str]] = None,
) -> Dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    py_dir = Path(sys.executable).resolve().parent
    extra_paths = list(prepend_paths) if prepend_paths else []
    extra_paths.extend([str(py_dir), str(py_dir / "Scripts")])
    env["PATH"] = os.pathsep.join(extra_paths + [env.get("PATH", "")])
    if extra_env:
        env.update(extra_env)
    return env


def run_command(
    command,
    log_path: Path,
    extra_env: Optional[Dict[str, str]] = None,
    prepend_paths: Optional[Sequence[str]] = None,
) -> None:
    env = _augmented_env(extra_env, prepend_paths=prepend_paths)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with log_path.open("a", encoding="utf-8") as log:
            subprocess.run(
                command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True
            )
    except subprocess.CalledProcessError as exc:
        tail = ""
        try:
            lines = [
                line
                for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines()
                if line.strip()
            ]
            tail = "\n".join(lines[-10:])
        except OSError:
            pass
        script_name = Path(str(command[1])).name if len(command) > 1 else Path(str(command[0])).name
        msg = f"命令 {script_name} 执行失败（退出码 {exc.returncode}）"
        if tail:
            msg = f"{msg}：\n{tail}"
        raise RuntimeError(msg) from exc


def validate_grid(reference: Path, other: Path) -> None:
    import nibabel as nib
    import numpy as np

    a, b = nib.load(str(reference)), nib.load(str(other))
    if len(a.shape) != 3 or a.shape != b.shape:
        raise ValueError("需要同形状的三维影像与标签")
    if not np.allclose(a.affine, b.affine, atol=1e-4, rtol=0):
        raise ValueError("影像与标签空间不一致，请先重采样")
    if a.header.get_xyzt_units()[0] != "mm" or b.header.get_xyzt_units()[0] != "mm":
        raise ValueError("本系统要求 NIfTI 明确使用 mm 空间单位")
    if not np.all(np.isfinite(a.affine)):
        raise ValueError("无效空间变换")


def run_stage(
    case_dir: Path,
    stage: str,
    log_path: Path,
    seg_mode: Optional[str] = None,
) -> None:
    case = json.loads((case_dir / "case.json").read_text(encoding="utf-8"))
    raw = case_dir / "input" / "image_0000.nii.gz"
    seg = case_dir / "segmentation" / "image.nii.gz"
    reg_dir = case_dir / "registration"
    warped = reg_dir / "warped_template_seg.nii.gz"
    out = case_dir / "morphometry"

    if stage == "segmentation":
        caps = discover_segmentation_capabilities()
        mode = seg_mode or case.get("seg_mode") or caps["default_mode"] or "2d"
        if mode not in SEG_MODES:
            raise ValueError(f"不支持的分割模式：{mode}")
        device, _, _ = _cuda_info()
        nnunet_results = Path(str(caps["nnunet_results"]))
        dataset_id = str(caps["dataset_id"])
        aug_path = _augmented_env()["PATH"]
        has_cli = shutil.which("nnUNetv2_predict", path=aug_path) is not None
        has_ens_cli = shutil.which("nnUNetv2_ensemble", path=aug_path) is not None
        seg.parent.mkdir(parents=True, exist_ok=True)

        if mode == "ensemble":
            if not (has_cli and has_ens_cli):
                raise RuntimeError("未在当前 Python 环境中找到 nnUNetv2_predict / nnUNetv2_ensemble")
            run_command(
                [
                    sys.executable, str(ROOT / "segment_nnunet.py"),
                    "-i", str(raw.parent),
                    "-o", str(seg.parent),
                    "-d", dataset_id,
                    "-c", "2d", "3d_fullres",
                    "-f", "all",
                    "--ensemble",
                    "--force",
                    "--nnunet-results", str(nnunet_results),
                    "--device", device,
                ],
                log_path,
            )
        elif not os.environ.get("KNEE_MODEL_DIR") and has_cli:
            run_command(
                [
                    sys.executable, str(ROOT / "segment_nnunet.py"),
                    "-i", str(raw.parent),
                    "-o", str(seg.parent),
                    "-d", dataset_id,
                    "-c", mode,
                    "-f", "all",
                    "--nnunet-results", str(nnunet_results),
                    "--device", device,
                ],
                log_path,
            )
        else:
            # A fresh child process releases model GPU memory when this stage ends.
            code = (
                "import sys; from app.server.segment_service import predictor_service; "
                "predictor_service.predict_from_files([[sys.argv[1]]], sys.argv[2])"
            )
            run_command(
                [sys.executable, "-c", code, str(raw), str(seg.parent)],
                log_path,
                extra_env={
                    "KNEE_SEG_CONFIG": mode,
                    "nnUNet_results": str(nnunet_results),
                },
            )
        if not seg.is_file():
            raise RuntimeError("未生成预期的分割文件 image.nii.gz")
        validate_grid(raw, seg)
    elif stage == "registration":
        validate_grid(raw, seg)
        template = TEMPLATES / ("KL0_R" if case["knee_side"] == "right" else "KL0_L")
        tmpl_img = template / "KL0_template_dess.nii.gz"
        tmpl_seg = template / "KL0_template_seg.nii.gz"
        if not tmpl_img.is_file() or not tmpl_seg.is_file():
            raise FileNotFoundError(f"缺少模板文件：{template}")
        reg_env = discover_registration_env()
        if not reg_env["ready"]:
            raise RuntimeError(
                "未找到 uniGradICON 配准命令 unigradicon-register，请安装 unigradicon 或设置 KNEE_REG_PYTHON。"
            )
        run_command(
            [
                reg_env["python"] or sys.executable, str(ROOT / "register_unigradicon.py"),
                "--fixed-image", str(raw),
                "--fixed-seg", str(seg),
                "--template-image", str(tmpl_img),
                "--template-seg", str(tmpl_seg),
                "--out-dir", str(reg_dir),
                "--fail-on-qc",
            ],
            log_path,
            prepend_paths=reg_env["extra_paths"],
        )
        validate_grid(seg, warped)
    elif stage == "morphometry":
        validate_grid(seg, warped)
        out.mkdir(exist_ok=True)
        for stale in ("clinical_report.pdf", "clinical_report.png"):
            p_stale = out / stale
            if p_stale.exists():
                p_stale.unlink()
        # CLI fixes the v16-final flags and writes all reporting sidecars.
        run_command(
            [
                sys.executable, str(ROOT / "morphology_gpu.py"),
                "--seg", str(seg),
                "--registration", str(warped),
                "--knee-side", case["knee_side"],
                "--output", str(out / "MorphQuant.csv"),
                "--save-meta-json", str(out / "MorphQuant_meta.json"),
                "--export-coverage-surfaces",
            ],
            log_path,
        )
        for name in (
            "MorphQuant.csv", "MorphQuant_Compartments.csv", "FCL_Areas.csv",
            "MorphQuant_meta.json", "femur_coverage.vtp", "tibia_coverage.vtp",
            "bone_coverage.vtp", "coverage_manifest.json",
            "femur_thickness.vtp", "tibia_thickness.vtp", "thickness_manifest.json",
        ):
            if not (out / name).is_file() or (out / name).stat().st_size == 0:
                raise RuntimeError(f"未生成完整结果：{name}")
    else:
        raise ValueError("未知阶段")


def ensure_clinical_report(case_dir: Path) -> tuple[Path, Path]:
    """Return (pdf_path, png_path), generating the A4 report on demand if missing."""
    out = case_dir / "morphometry"
    pdf_path = out / "clinical_report.pdf"
    png_path = out / "clinical_report.png"
    if (
        pdf_path.is_file() and pdf_path.stat().st_size > 0
        and png_path.is_file() and png_path.stat().st_size > 0
    ):
        return pdf_path, png_path

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from clinical_report import generate_clinical_report

    case = json.loads((case_dir / "case.json").read_text(encoding="utf-8"))
    generate_clinical_report(
        image_path=case_dir / "input" / "image_0000.nii.gz",
        seg_path=case_dir / "segmentation" / "image.nii.gz",
        warped_seg_path=case_dir / "registration" / "warped_template_seg.nii.gz",
        morph_csv=out / "MorphQuant.csv",
        out_pdf=pdf_path,
        out_png=png_path,
        compartments_csv=out / "MorphQuant_Compartments.csv",
        areas_csv=out / "FCL_Areas.csv",
        qc_json=case_dir / "registration" / "registration_qc.json",
        femur_vtp=out / "femur_thickness.vtp",
        tibia_vtp=out / "tibia_thickness.vtp",
        case_id=str(case.get("filename") or case_dir.name),
        knee_side=str(case.get("knee_side") or "right"),
        seg_mode=case.get("seg_mode"),
    )
    return pdf_path, png_path
