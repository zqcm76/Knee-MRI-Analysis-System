import threading

from PyQt5.QtCore import QThread, pyqtSignal

if __package__:
    from . import api_client
else:
    import api_client
# 如果你的接口文件仍叫 get_seg.py，改成：
# import get_seg as api_client


class HealthCheckWorker(QThread):
    health_ready = pyqtSignal(dict)
    health_failed = pyqtSignal(str)

    def __init__(self, server_url=api_client.LOCAL_URL, parent=None):
        super().__init__(parent)
        self.server_url = server_url

    def run(self):
        try:
            info = api_client.get_health(server_url=self.server_url)
            self.health_ready.emit(info)
        except Exception as exc:
            self.health_failed.emit(str(exc))


class ReportDownloadWorker(QThread):
    downloaded = pyqtSignal(str)
    failed = pyqtSignal(str)

    def __init__(self, case_id, artifact_name, save_dir, server_url=api_client.LOCAL_URL, parent=None):
        super().__init__(parent)
        self.case_id = case_id
        self.artifact_name = artifact_name
        self.save_dir = save_dir
        self.server_url = server_url

    def run(self):
        try:
            path = api_client.download_result(
                case_id=self.case_id,
                name=self.artifact_name,
                save_dir=self.save_dir,
                server_url=self.server_url,
            )
            self.downloaded.emit(path)
        except Exception as exc:
            self.failed.emit(str(exc))


class TaskLogWorker(QThread):
    log_ready = pyqtSignal(str)

    def __init__(self, task_id, server_url=api_client.LOCAL_URL, tail=80, parent=None):
        super().__init__(parent)
        self.task_id = task_id
        self.server_url = server_url
        self.tail = tail

    def run(self):
        try:
            payload = api_client.get_task_log(
                task_id=self.task_id, tail=self.tail, server_url=self.server_url
            )
            self.log_ready.emit(str(payload.get("text") or ""))
        except Exception:
            pass


class CaseDownloadWorker(QThread):
    progress = pyqtSignal(str)
    bundle_ready = pyqtSignal(dict)
    failed = pyqtSignal(str)

    def __init__(self, case_info, save_dir, server_url=api_client.LOCAL_URL, parent=None):
        super().__init__(parent)
        self.case_info = dict(case_info)
        self.save_dir = save_dir
        self.server_url = server_url
        self._stop_event = threading.Event()

    def stop(self):
        self._stop_event.set()

    def run(self):
        try:
            cid = str(self.case_info["case_id"])
            done = set(self.case_info.get("done") or [])
            wanted = ["input"]
            if "segmentation" in done:
                wanted.append("segmentation")
            if "registration" in done:
                wanted.extend(["registration", "qc"])
            if "morphometry" in done:
                wanted.extend([
                    "femur_thickness",
                    "tibia_thickness",
                    "thickness_manifest",
                    "bone_coverage",
                    "coverage_manifest",
                    "metrics",
                    "compartments",
                    "areas",
                    "metadata",
                ])

            files = {}
            for name in wanted:
                if self._stop_event.is_set():
                    return
                self.progress.emit(f"正在下载历史病例文件：{name}")
                files[name] = api_client.download_result(
                    case_id=cid,
                    name=name,
                    save_dir=self.save_dir,
                    server_url=self.server_url,
                )

            metrics = summary = qc = None
            import json
            from pathlib import Path

            if "qc" in files:
                qc = json.loads(Path(files["qc"]).read_text(encoding="utf-8"))
            if "morphometry" in done:
                metrics = api_client.get_metrics(cid, server_url=self.server_url)
                try:
                    summary = api_client.get_summary(cid, server_url=self.server_url)
                except Exception:
                    summary = None

            self.bundle_ready.emit({
                "case_id": cid,
                "knee_side": self.case_info.get("knee_side") or "right",
                "filename": self.case_info.get("filename") or cid,
                "seg_mode": self.case_info.get("seg_mode"),
                "done": sorted(done),
                "mri_path": files["input"],
                "files": files,
                "qc": qc,
                "metrics": metrics,
                "summary": summary,
                "has_coverage": "bone_coverage" in files and "coverage_manifest" in files,
                "has_thickness": (
                    "femur_thickness" in files
                    and "tibia_thickness" in files
                    and "thickness_manifest" in files
                ),
            })
        except Exception as exc:
            self.failed.emit(str(exc))


class AnalysisWorker(QThread):
    # 不覆盖 QThread 自带的 finished 信号。
    case_created = pyqtSignal(str)
    task_created = pyqtSignal(str)
    status_changed = pyqtSignal(str)
    phase_changed = pyqtSignal(int, str)
    result_ready = pyqtSignal(dict)
    failed = pyqtSignal(str)
    waiting_stopped = pyqtSignal()

    def __init__(
        self,
        operation,
        file_path=None,
        knee_side=None,
        case_id=None,
        task_id=None,
        seg_mode=None,
        save_dir="cache",
        server_url=api_client.LOCAL_URL,
        parent=None,
    ):
        super().__init__(parent)

        self.operation = operation
        self.file_path = file_path
        self.knee_side = knee_side
        self.case_id = case_id
        self.task_id = task_id
        self.seg_mode = seg_mode
        self.save_dir = save_dir
        self.server_url = server_url

        self._stop_event = threading.Event()

    def stop_waiting(self):
        """停止客户端等待，不取消服务器上的计算。"""
        self._stop_event.set()

    def cancel(self):
        """兼容旧代码的方法名，实际含义仍是停止等待。"""
        self.stop_waiting()

    def _check_stopped(self):
        if self._stop_event.is_set():
            raise InterruptedError("已停止等待")

    def run(self):
        try:
            if self.operation not in api_client.OPERATIONS:
                raise ValueError(f"未知操作：{self.operation}")

            if self.task_id and not self.case_id:
                raise ValueError("恢复查询时需要同时提供 case_id 和 task_id")

            self._check_stopped()

            # 1. 首次使用时上传 MRI。
            if not self.case_id:
                if self.operation not in {"segmentation", "analysis"}:
                    raise ValueError("配准和指标计算需要已有的 case_id")

                if not self.file_path or not self.knee_side:
                    raise ValueError("首次上传需要 MRI 路径和左右膝信息")

                self.status_changed.emit("正在上传 MRI…")
                self.phase_changed.emit(0, "准备：上传 MRI")

                response = api_client.upload_case(
                    file_path=self.file_path,
                    knee_side=self.knee_side,
                    server_url=self.server_url,
                )

                self.case_id = response["case_id"]

                # 即使用户在上传期间停止等待，也保存已创建的 ID。
                self.case_created.emit(self.case_id)

            self._check_stopped()

            # 2. 没有任务 ID 时启动任务；已有 ID 时只恢复查询。
            if not self.task_id:
                self.phase_changed.emit(0, "准备：提交任务")
                self.status_changed.emit("正在提交任务…")

                response = api_client.start_task(
                    case_id=self.case_id,
                    operation=self.operation,
                    server_url=self.server_url,
                    seg_mode=self.seg_mode,
                )

                self.task_id = response["task_id"]
                self.task_created.emit(self.task_id)

            self._check_stopped()

            # 3. 查询任务，直到完成、失败或用户停止等待。
            self._wait_for_task()

            # 4. 下载结果；网络和文件操作仍在线程中执行。
            result = self._collect_results()

            self._check_stopped()
            self.phase_changed.emit(4, "结果已下载，正在加载显示")
            self.result_ready.emit(result)

        except InterruptedError:
            self.waiting_stopped.emit()

        except Exception as exc:
            if self._stop_event.is_set():
                self.waiting_stopped.emit()
            else:
                self.failed.emit(str(exc))

    def _wait_for_task(self):
        stage_names = {
            "segmentation": "分割",
            "registration": "配准",
            "morphometry": "形态学指标计算",
        }

        while True:
            self._check_stopped()

            task = api_client.get_task(
                task_id=self.task_id,
                server_url=self.server_url,
            )

            self._check_stopped()

            # 避免误用其他病例的任务 ID。
            if task.get("case_id") != self.case_id:
                raise RuntimeError("任务所属病例与当前病例不一致")

            status = task.get("status")
            stage = task.get("stage")

            if status == "completed":
                self.phase_changed.emit(4, "计算完成，下载结果")
                self.status_changed.emit("计算完成，正在获取结果…")
                return

            if status == "failed":
                error = task.get("error") or "服务器未提供错误详情"
                raise RuntimeError(f"服务器任务失败（{stage_names.get(stage, stage or '未知阶段')}）：{error}")

            if status == "queued":
                self.phase_changed.emit(0, "准备：服务器排队中")
                self.status_changed.emit("任务已提交，正在排队…")

            elif status == "running":
                label = stage_names.get(stage, stage or "处理")
                self.phase_changed.emit(
                    {"segmentation": 1, "registration": 2, "morphometry": 3}.get(stage, 0),
                    f"正在执行：{label}")
                self.status_changed.emit(f"正在执行{label}…")

            else:
                raise RuntimeError(f"未知任务状态：{status}")

            # 等待两秒；收到 stop_waiting() 时会提前结束等待。
            if self._stop_event.wait(2):
                raise InterruptedError("已停止等待")

    def _collect_results(self):
        result = {
            "case_id": self.case_id,
            "task_id": self.task_id,
            "operation": self.operation,
            "files": {},
            "metrics": None,
        }

        downloads = {
            "segmentation": [
                "segmentation",
            ],
            "registration": [
                "registration",
                "qc",
            ],
            "morphometry": [
                "femur_thickness",
                "tibia_thickness",
                "thickness_manifest",
                "bone_coverage",
                "coverage_manifest",
                "metrics",
                "compartments",
                "areas",
                "metadata",
            ],
            "analysis": [
                "registration",
                "segmentation",
                "femur_thickness",
                "tibia_thickness",
                "thickness_manifest",
                "bone_coverage",
                "coverage_manifest",
                "qc",
                "metrics",
                "compartments",
                "areas",
                "metadata",
            ],
        }

        for name in downloads[self.operation]:
            self._check_stopped()
            self.status_changed.emit(f"正在下载结果：{name}")

            path = api_client.download_result(
                case_id=self.case_id,
                name=name,
                save_dir=self.save_dir,
                server_url=self.server_url,
            )
            result["files"][name] = path

        self._check_stopped()

        if self.operation in {"morphometry", "analysis"}:
            result["metrics"] = api_client.get_metrics(
                case_id=self.case_id,
                server_url=self.server_url,
            )
            try:
                result["summary"] = api_client.get_summary(
                    case_id=self.case_id,
                    server_url=self.server_url,
                )
            except Exception:
                result["summary"] = None

        return result
