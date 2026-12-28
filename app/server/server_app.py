import csv
import gzip
import json
import math
import os
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, Literal, Optional, Set
from uuid import UUID, uuid4

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse

from . import analysis_service
from .segment_service import ModelCache
from .timing import timed

STAGES = ("segmentation", "registration", "morphometry")
STAGE_REQUIRED_FILES = {
    "segmentation": ("segmentation/image.nii.gz",),
    "registration": (
        "registration/warped_template_seg.nii.gz",
        "registration/registration_qc.json",
    ),
    "morphometry": (
        "morphometry/MorphQuant.csv",
        "morphometry/bone_coverage.vtp",
        "morphometry/thickness_manifest.json",
    ),
}

tasks: Dict[str, dict] = {}
case_states: Dict[str, dict] = {}
lock = threading.Lock()


def _data_dir() -> Path:
    return analysis_service.DATA


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def write_case_meta(case_dir: Path, meta: dict) -> None:
    target = case_dir / "case.json"
    tmp = case_dir / f".case.json.{uuid4().hex}.tmp"
    tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, target)


def read_case_meta(case_dir: Path) -> dict:
    meta = json.loads((case_dir / "case.json").read_text(encoding="utf-8"))
    if not isinstance(meta, dict):
        raise ValueError("case.json 格式无效")
    return meta


def verify_done_stages(case_dir: Path, claimed_done: Iterable[str]) -> Set[str]:
    claimed = set(claimed_done)
    verified: Set[str] = set()
    for stage in STAGES:
        if stage not in claimed:
            break
        reqs = STAGE_REQUIRED_FILES[stage]
        if all((case_dir / rel).is_file() and (case_dir / rel).stat().st_size > 0 for rel in reqs):
            verified.add(stage)
        else:
            break
    return verified


def _ordered_stages(done: Set[str]) -> list:
    return [s for s in STAGES if s in done]


def restore_persisted_cases() -> int:
    base = _data_dir()
    base.mkdir(parents=True, exist_ok=True)
    restored = 0
    for entry in base.iterdir():
        if not entry.is_dir():
            continue
        try:
            UUID(entry.name)
        except ValueError:
            continue
        meta_file = entry / "case.json"
        if not meta_file.is_file():
            continue
        try:
            meta = read_case_meta(entry)
        except Exception:
            continue
        cid = str(meta.get("case_id") or entry.name)
        verified = verify_done_stages(entry, meta.get("done", []))
        with lock:
            if cid not in case_states:
                case_states[cid] = {"done": verified, "active": None}
                restored += 1
    return restored


@asynccontextmanager
async def lifespan(app):
    _data_dir().mkdir(parents=True, exist_ok=True)
    restore_persisted_cases()
    app.state.pool = ThreadPoolExecutor(max_workers=1)
    app.state.models = ModelCache()
    try:
        yield
    finally:
        app.state.pool.shutdown(wait=True)
        app.state.models.clear()


app = FastAPI(title="Knee MRI Analysis API", lifespan=lifespan)


def case_path(case_id) -> Path:
    cid = str(case_id)
    path = _data_dir() / cid
    meta_file = path / "case.json"
    if not meta_file.is_file():
        raise HTTPException(404, "病例不存在")
    with lock:
        if cid not in case_states:
            try:
                meta = read_case_meta(path)
                verified = verify_done_stages(path, meta.get("done", []))
            except Exception as exc:
                raise HTTPException(500, f"无法读取病例元数据：{exc}") from exc
            case_states[cid] = {"done": verified, "active": None}
    return path


def _case_summary(case_dir: Path) -> dict:
    meta = read_case_meta(case_dir)
    cid = case_dir.name
    with lock:
        state = case_states.get(cid)
        if state is None:
            done = verify_done_stages(case_dir, meta.get("done", []))
            active = None
        else:
            done = set(state["done"])
            active = state["active"]
    return {
        "case_id": cid,
        "filename": meta.get("filename") or "image_0000.nii.gz",
        "knee_side": meta.get("knee_side"),
        "seg_mode": meta.get("seg_mode"),
        "done": _ordered_stages(done),
        "active": active,
        "created_at": meta.get("created_at"),
        "last_task_id": meta.get("last_task_id"),
    }


@app.get("/health")
def health():
    return analysis_service.get_health_info()


@app.get("/cases")
def list_cases():
    base = _data_dir()
    base.mkdir(parents=True, exist_ok=True)
    items = []
    for entry in base.iterdir():
        if not entry.is_dir():
            continue
        try:
            UUID(entry.name)
        except ValueError:
            continue
        if not (entry / "case.json").is_file():
            continue
        try:
            items.append(_case_summary(entry))
        except Exception:
            continue
    items.sort(key=lambda x: str(x.get("created_at") or ""), reverse=True)
    return {"cases": items}


@app.get("/cases/{case_id}")
def get_case(case_id: UUID):
    path = case_path(case_id)
    return _case_summary(path)


@app.delete("/cases/{case_id}")
def delete_case(case_id: UUID):
    cid = str(case_id)
    path = case_path(case_id)
    with lock:
        state = case_states.get(cid)
        if state and state["active"]:
            raise HTTPException(409, "该病例有正在运行或排队的任务，无法删除")
        case_states.pop(cid, None)
    shutil.rmtree(path, ignore_errors=True)
    return {"deleted": cid}


@app.post("/cases", status_code=201)
def create_case(
    file: UploadFile = File(...),
    knee_side: Literal["left", "right"] = Form(...),
):
    original_filename = Path(file.filename or "").name
    lower_name = original_filename.lower()
    if lower_name.endswith(".nii.gz"):
        is_gz = True
    elif lower_name.endswith(".nii"):
        is_gz = False
    else:
        raise HTTPException(400, "仅支持 .nii 或 .nii.gz 格式")

    case_id = str(uuid4())
    path = _data_dir() / case_id
    input_dir = path / "input"
    input_dir.mkdir(parents=True)
    raw = input_dir / "image_0000.nii.gz"
    temp_nii = input_dir / "_upload.nii"
    try:
        target = raw if is_gz else temp_nii
        with target.open("wb") as dst:
            shutil.copyfileobj(file.file, dst)
        import nibabel as nib
        import numpy as np

        image = nib.load(str(target), mmap=False)
        try:
            if len(image.shape) != 3:
                raise ValueError("需要三维 MRI")
            # Force compressed/uncompressed data validation, not just header parsing.
            arr = np.asanyarray(image.dataobj)
            if not np.all(np.isfinite(arr)):
                raise ValueError("图像包含非有限数值")
        finally:
            image.uncache()
            del image
        if not is_gz:
            with temp_nii.open("rb") as src, gzip.open(raw, "wb") as dst:
                shutil.copyfileobj(src, dst)
            temp_nii.unlink()
    except Exception as exc:
        shutil.rmtree(path, ignore_errors=True)
        raise HTTPException(400, f"无法读取三维 NIfTI：{exc}") from exc
    finally:
        file.file.close()

    created_at = _now_iso()
    meta = {
        "case_id": case_id,
        "knee_side": knee_side,
        "filename": original_filename,
        "created_at": created_at,
        "seg_mode": None,
        "done": [],
        "last_task_id": None,
    }
    write_case_meta(path, meta)
    with lock:
        case_states[case_id] = {"done": set(), "active": None}
    return {
        "case_id": case_id,
        "knee_side": knee_side,
        "filename": original_filename,
        "created_at": created_at,
    }


def execute_task(task_id: str, path: Path, stages: list, seg_mode: Optional[str], models: ModelCache) -> None:
    case_id = path.name
    log_path = path / f"{task_id}.log"
    try:
        with timed('task.total', log_path):
            for stage in stages:
                with lock:
                    tasks[task_id].update(status="running", stage=stage)

                with timed(f'{stage}', log_path):
                    analysis_service.run_stage(
                        path, stage, log_path=log_path, seg_mode=seg_mode, models=models
                    )

                with lock:
                    case_states[case_id]["done"].add(stage)
                    meta = read_case_meta(path)
                    meta["done"] = _ordered_stages(case_states[case_id]["done"])
                    if stage == "segmentation" and seg_mode:
                        meta["seg_mode"] = seg_mode
                    meta["last_task_id"] = task_id
                    write_case_meta(path, meta)
            with lock:
                tasks[task_id].update(status="completed", stage=None)
    except Exception as exc:
        with lock:
            tasks[task_id].update(status="failed", error=str(exc))
    finally:
        with lock:
            case_states[case_id]["active"] = None


@app.post("/cases/{case_id}/tasks/{operation}", status_code=202)
def start_task(
    case_id: UUID,
    operation: Literal["segmentation", "registration", "morphometry", "analysis"],
    request: Request,
    seg_mode: Optional[Literal["ensemble", "2d", "3d_fullres"]] = Query(default=None),
):
    path = case_path(case_id)
    cid = str(case_id)
    task_id = str(uuid4())
    with lock:
        state = case_states[cid]
        if state["active"]:
            raise HTTPException(409, "该病例已有排队或运行中的任务")
        meta = read_case_meta(path)
        prev_seg_mode = meta.get("seg_mode")
        if operation == "analysis":
            # If user explicitly requests a different segmentation mode,
            # rerun segmentation and downstream stages cleanly.
            if (
                seg_mode is not None
                and "segmentation" in state["done"]
                and prev_seg_mode
                and seg_mode != prev_seg_mode
            ):
                done_preview: Set[str] = set()
                stages = list(STAGES)
            else:
                first = next(
                    (i for i, stage in enumerate(STAGES) if stage not in state["done"]),
                    len(STAGES),
                )
                stages = list(STAGES[first:])
                done_preview = set(state["done"]).intersection(STAGES[:first])
        else:
            index = STAGES.index(operation)
            if not set(STAGES[:index]).issubset(state["done"]):
                raise HTTPException(409, "请先完成此前的分割或配准步骤")
            done_preview = set(state["done"]).difference(STAGES[index:])
            stages = [operation]

        try:
            resolved_mode = analysis_service.validate_stage_prerequisites(
                meta["knee_side"], stages, seg_mode or prev_seg_mode
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

        state["done"] = done_preview
        meta["done"] = _ordered_stages(done_preview)
        if "segmentation" in stages:
            meta["seg_mode"] = resolved_mode
        meta["last_task_id"] = task_id
        write_case_meta(path, meta)

        tasks[task_id] = {
            "task_id": task_id,
            "case_id": cid,
            "status": "queued",
            "stage": None,
            "seg_mode": resolved_mode,
            "error": None,
        }
        state["active"] = task_id
        request.app.state.pool.submit(execute_task, task_id, path, stages, resolved_mode, request.app.state.models)
    return {
        "task_id": task_id,
        "status": "queued",
        "seg_mode": resolved_mode,
        "stages": stages,
    }


@app.get("/tasks/{task_id}")
def task_status(task_id: UUID):
    with lock:
        task = tasks.get(str(task_id))
        if task is None:
            raise HTTPException(404, "任务不存在")
        return dict(task)


@app.get("/tasks/{task_id}/log")
def task_log(task_id: UUID, tail: int = Query(default=80, ge=1, le=500)):
    with lock:
        task = tasks.get(str(task_id))
        if task is None:
            raise HTTPException(404, "任务不存在")
        cid = task["case_id"]
    log_file = _data_dir() / cid / f"{task_id}.log"
    if not log_file.is_file():
        return {"task_id": str(task_id), "lines": [], "text": ""}
    lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines()[-tail:]
    return {"task_id": str(task_id), "lines": lines, "text": "\n".join(lines)}


ARTIFACTS = {
    "input": (None, "input/image_0000.nii.gz"),
    "femur_thickness": ("morphometry", "morphometry/femur_thickness.vtp"),
    "tibia_thickness": ("morphometry", "morphometry/tibia_thickness.vtp"),
    "thickness_manifest": ("morphometry", "morphometry/thickness_manifest.json"),
    "segmentation": ("segmentation", "segmentation/image.nii.gz"),
    "registration": ("registration", "registration/warped_template_seg.nii.gz"),
    "qc": ("registration", "registration/registration_qc.json"),
    "metrics": ("morphometry", "morphometry/MorphQuant.csv"),
    "compartments": ("morphometry", "morphometry/MorphQuant_Compartments.csv"),
    "areas": ("morphometry", "morphometry/FCL_Areas.csv"),
    "metadata": ("morphometry", "morphometry/MorphQuant_meta.json"),
    "femur_coverage": ("morphometry", "morphometry/femur_coverage.vtp"),
    "tibia_coverage": ("morphometry", "morphometry/tibia_coverage.vtp"),
    "bone_coverage": ("morphometry", "morphometry/bone_coverage.vtp"),
    "coverage_manifest": ("morphometry", "morphometry/coverage_manifest.json"),
    "report_pdf": ("morphometry", "morphometry/clinical_report.pdf"),
    "report_png": ("morphometry", "morphometry/clinical_report.png"),
}


def result_file(case_id, name) -> Path:
    path = case_path(case_id)
    if name not in ARTIFACTS:
        raise HTTPException(404, "未知结果文件")
    stage, relative = ARTIFACTS[name]
    with lock:
        state = case_states[str(case_id)]
        if state["active"] or (stage is not None and stage not in state["done"]):
            raise HTTPException(409, "结果尚未就绪")
    file = path / relative
    if name in ("report_pdf", "report_png") and (not file.is_file() or file.stat().st_size == 0):
        try:
            analysis_service.ensure_clinical_report(path)
        except Exception as exc:
            raise HTTPException(500, f"生成定量报告失败：{exc}") from exc
    if not file.is_file():
        raise HTTPException(404, "结果文件不存在")
    return file


@app.get("/cases/{case_id}/files/{name}")
def download(case_id: UUID, name: str):
    file = result_file(case_id, name)
    return FileResponse(file, filename=file.name)


@app.get("/cases/{case_id}/metrics")
def metrics(case_id: UUID):
    file = result_file(case_id, "metrics")
    regions = {}
    with file.open(encoding="utf-8-sig", newline="") as src:
        for row in csv.DictReader(src):
            metric = row.pop("Row")
            for roi, text in row.items():
                value = float(text)
                regions.setdefault(roi, {})[metric] = value if math.isfinite(value) else None
    return {
        "case_id": str(case_id),
        "regions": regions,
        "units": {
            "FCL": "%",
            "Mean Thickness": "mm",
            "Surface Area": "mm²",
            "Volume": "mm³",
        },
    }


@app.get("/cases/{case_id}/summary")
def summary(case_id: UUID):
    metrics_file = result_file(case_id, "metrics")
    path = case_path(case_id)
    meta = read_case_meta(path)
    out = path / "morphometry"
    from clinical_report import compute_morphometry_summary

    payload = compute_morphometry_summary(
        morph_csv=metrics_file,
        compartments_csv=out / "MorphQuant_Compartments.csv",
        areas_csv=out / "FCL_Areas.csv",
        qc_json=path / "registration" / "registration_qc.json",
    )
    payload.update({
        "case_id": str(case_id),
        "filename": meta.get("filename"),
        "knee_side": meta.get("knee_side"),
        "seg_mode": meta.get("seg_mode"),
    })
    return payload
