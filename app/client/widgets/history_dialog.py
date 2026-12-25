from pathlib import Path

from PyQt5 import QtWidgets
from PyQt5.QtCore import Qt

if __package__:
    from .. import api_client
    from ..case_loader import discover_local_case_bundle
else:
    import api_client
    from case_loader import discover_local_case_bundle


class HistoryDialog(QtWidgets.QDialog):
    """Load either a persisted server case or an offline local result directory."""

    def __init__(self, server_url, parent=None):
        super().__init__(parent)
        self.server_url = server_url
        self.selected_server_case = None
        self.selected_local_bundle = None
        self._server_cases = []
        self._local_dir = None
        self._local_mri_override = None

        self.setWindowTitle("历史病例 / 加载本地结果")
        self.resize(760, 480)

        layout = QtWidgets.QVBoxLayout(self)
        self.tabs = QtWidgets.QTabWidget(self)
        self.tabs.addTab(self._build_server_tab(), "服务端历史病例")
        self.tabs.addTab(self._build_local_tab(), "本地离线结果目录")
        layout.addWidget(self.tabs, 1)

        close_row = QtWidgets.QHBoxLayout()
        close_row.addStretch()
        cancel_btn = QtWidgets.QPushButton("取消")
        cancel_btn.clicked.connect(self.reject)
        close_row.addWidget(cancel_btn)
        layout.addLayout(close_row)

        self.refresh_server_cases()

    def _build_server_tab(self):
        tab = QtWidgets.QWidget()
        vbox = QtWidgets.QVBoxLayout(tab)
        top = QtWidgets.QHBoxLayout()
        self.server_status = QtWidgets.QLabel(f"服务器：{self.server_url}")
        self.server_status.setStyleSheet("color: #a6adb7;")
        top.addWidget(self.server_status, 1)
        refresh_btn = QtWidgets.QPushButton("刷新列表")
        refresh_btn.clicked.connect(self.refresh_server_cases)
        top.addWidget(refresh_btn)
        vbox.addLayout(top)

        self.case_table = QtWidgets.QTableWidget(0, 5)
        self.case_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.case_table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.case_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.case_table.setAlternatingRowColors(True)
        self.case_table.setHorizontalHeaderLabels(["文件名", "侧别", "分割模式", "已完成阶段", "创建时间"])
        self.case_table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.case_table.doubleClicked.connect(self._load_selected_server)
        vbox.addWidget(self.case_table, 1)

        btns = QtWidgets.QHBoxLayout()
        self.del_btn = QtWidgets.QPushButton("删除选中病例")
        self.del_btn.clicked.connect(self._delete_selected_server)
        btns.addWidget(self.del_btn)
        btns.addStretch()
        self.load_server_btn = QtWidgets.QPushButton("加载选中病例")
        self.load_server_btn.clicked.connect(self._load_selected_server)
        btns.addWidget(self.load_server_btn)
        vbox.addLayout(btns)
        return tab

    def _build_local_tab(self):
        tab = QtWidgets.QWidget()
        vbox = QtWidgets.QVBoxLayout(tab)
        desc = QtWidgets.QLabel(
            "选择本地已有的病例目录（支持服务端 cases/<id>/、客户端 cache/<id>/ 或研究目录 registrations/<id>/），"
            "可完全脱机加载分割、配准、三维覆盖/厚度与定量报告。"
        )
        desc.setWordWrap(True)
        desc.setStyleSheet("color: #a6adb7;")
        vbox.addWidget(desc)

        dir_row = QtWidgets.QHBoxLayout()
        self.local_dir_edit = QtWidgets.QLineEdit()
        self.local_dir_edit.setReadOnly(True)
        self.local_dir_edit.setPlaceholderText("请选择结果目录…")
        dir_row.addWidget(self.local_dir_edit, 1)
        pick_dir = QtWidgets.QPushButton("选择结果目录")
        pick_dir.clicked.connect(self._choose_local_dir)
        dir_row.addWidget(pick_dir)
        vbox.addLayout(dir_row)

        mri_row = QtWidgets.QHBoxLayout()
        self.local_mri_edit = QtWidgets.QLineEdit()
        self.local_mri_edit.setReadOnly(True)
        self.local_mri_edit.setPlaceholderText("可选：目录内不含原始 MRI 时在此手动指定 (.nii / .nii.gz)")
        mri_row.addWidget(self.local_mri_edit, 1)
        pick_mri = QtWidgets.QPushButton("指定 MRI")
        pick_mri.clicked.connect(self._choose_local_mri)
        mri_row.addWidget(pick_mri)
        vbox.addLayout(mri_row)

        self.local_preview = QtWidgets.QPlainTextEdit()
        self.local_preview.setReadOnly(True)
        self.local_preview.setPlaceholderText("选择目录后将在此预览检测到的文件…")
        vbox.addWidget(self.local_preview, 1)

        btns = QtWidgets.QHBoxLayout()
        btns.addStretch()
        self.load_local_btn = QtWidgets.QPushButton("离线加载")
        self.load_local_btn.setEnabled(False)
        self.load_local_btn.clicked.connect(self._confirm_local)
        btns.addWidget(self.load_local_btn)
        vbox.addLayout(btns)
        return tab

    def refresh_server_cases(self):
        try:
            payload = api_client.list_cases(self.server_url)
            cases = payload.get("cases") or []
            self._server_cases = cases
            self.server_status.setText(f"服务器已连接 · 共 {len(cases)} 例历史病例")
            self.case_table.setRowCount(len(cases))
            stage_map = {"segmentation": "分割", "registration": "配准", "morphometry": "指标"}
            for row, c in enumerate(cases):
                side_cn = "右膝" if c.get("knee_side") == "right" else "左膝"
                done_cn = " / ".join(stage_map.get(s, s) for s in (c.get("done") or [])) or "仅已上传"
                created = str(c.get("created_at") or "").replace("T", " ")[:19]
                vals = [
                    str(c.get("filename") or c.get("case_id")),
                    side_cn,
                    str(c.get("seg_mode") or "—"),
                    done_cn,
                    created,
                ]
                for col, text in enumerate(vals):
                    self.case_table.setItem(row, col, QtWidgets.QTableWidgetItem(text))
        except Exception as exc:
            self._server_cases = []
            self.case_table.setRowCount(0)
            self.server_status.setText(f"无法获取历史列表（可切换至“本地离线结果目录”）：{exc}")

    def _selected_case(self):
        row = self.case_table.currentRow()
        if 0 <= row < len(self._server_cases):
            return self._server_cases[row]
        return None

    def _load_selected_server(self):
        case = self._selected_case()
        if case is None:
            QtWidgets.QMessageBox.information(self, "提示", "请先选择一例服务端历史病例。")
            return
        if case.get("active"):
            QtWidgets.QMessageBox.information(self, "提示", "该病例正在运行任务，请稍候完成后再加载。")
            return
        self.selected_server_case = case
        self.accept()

    def _delete_selected_server(self):
        case = self._selected_case()
        if case is None:
            return
        ans = QtWidgets.QMessageBox.question(
            self, "确认删除", f"确定删除服务端病例【{case.get('filename') or case.get('case_id')}】及其所有缓存文件？"
        )
        if ans != QtWidgets.QMessageBox.Yes:
            return
        try:
            api_client.delete_case(case["case_id"], self.server_url)
            self.refresh_server_cases()
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "删除失败", str(exc))

    def _choose_local_dir(self):
        chosen = QtWidgets.QFileDialog.getExistingDirectory(self, "选择本地病例结果目录")
        if not chosen:
            return
        self._local_dir = chosen
        self.local_dir_edit.setText(chosen)
        self._refresh_local_preview()

    def _choose_local_mri(self):
        chosen, _ = QtWidgets.QFileDialog.getOpenFileName(self, "选择原始 MRI", "", "NIfTI (*.nii.gz *.nii)")
        if not chosen:
            return
        self._local_mri_override = chosen
        self.local_mri_edit.setText(chosen)
        self._refresh_local_preview()

    def _refresh_local_preview(self):
        if not self._local_dir:
            return
        try:
            bundle = discover_local_case_bundle(
                self._local_dir, mri_path=self._local_mri_override
            )
            self._pending_bundle = bundle
            lines = [
                f"病例：{bundle['filename']}  （侧别：{bundle['knee_side']}）",
                f"原始 MRI：{bundle['mri_path'] or '未自动找到（可点右侧“指定 MRI”补充）'}",
                f"检测到的结果文件（{len(bundle['files'])} 项）：",
            ]
            for k, p in bundle["files"].items():
                lines.append(f"  - {k}: {Path(p).name}")
            if not bundle["files"] and not bundle["mri_path"]:
                lines.append("  （未识别到支持的 MRI 或分析结果文件）")
            self.local_preview.setPlainText("\n".join(lines))
            self.load_local_btn.setEnabled(bool(bundle["mri_path"] or bundle["files"]))
        except Exception as exc:
            self._pending_bundle = None
            self.local_preview.setPlainText(f"扫描失败：{exc}")
            self.load_local_btn.setEnabled(False)

    def _confirm_local(self):
        bundle = getattr(self, "_pending_bundle", None)
        if bundle is None:
            return
        self.selected_local_bundle = bundle
        self.accept()
