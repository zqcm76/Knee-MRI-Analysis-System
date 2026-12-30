import json
import os
import sys
from pathlib import Path
from PyQt5 import QtWidgets
from PyQt5.QtCore import Qt, QTimer, QElapsedTimer, QSize, QPoint
import vtkmodules.all as vtk
from PyQt5.QtGui import QIcon, QKeySequence

if __package__:
    from .widgets.theme import apply_theme
    from .widgets.analysis_controls import make_toolbar, AnalysisDialog, ShortcutsDialog
    from .widgets.thickness_views import ThicknessViews
    from .widgets import (KneeSideSwitch, seg_modify_dialog, DisplaySettingsWidget,
                          ProgressPanel, ViewGrid, MetricsDialog, QcDialog, HistoryDialog, TaskProgressDialog)
    from . import vtk_loader
    from .case_loader import (
        format_cursor_readout,
        format_pick_readout,
        reslice_plane_to_voxel,
        step_voxel_in_view,
        voxel_to_world_ras,
        world_ras_to_voxel,
    )
    from .AnalysisWorker import AnalysisWorker, HealthCheckWorker, TaskLogWorker, CaseDownloadWorker
else:
    from widgets.theme import apply_theme
    from widgets.analysis_controls import make_toolbar, AnalysisDialog, ShortcutsDialog
    from widgets.thickness_views import ThicknessViews
    from widgets import (KneeSideSwitch, seg_modify_dialog, DisplaySettingsWidget,
                         ProgressPanel, ViewGrid, MetricsDialog, QcDialog, HistoryDialog, TaskProgressDialog)
    import vtk_loader
    from case_loader import (
        format_cursor_readout,
        format_pick_readout,
        reslice_plane_to_voxel,
        step_voxel_in_view,
        voxel_to_world_ras,
        world_ras_to_voxel,
    )
    from AnalysisWorker import AnalysisWorker, HealthCheckWorker, TaskLogWorker, CaseDownloadWorker


class NiftiSurfaceViewer(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        apply_theme(QtWidgets.QApplication.instance())
        self.server_url = os.environ.get("KNEE_SERVER_URL", "http://127.0.0.1:8000")
        self.current_nii_path = None
        self.current_volume = self.current_seg_volume = None
        self.case_id = self.task_id = self.operation = None
        self.worker = None
        self.health_worker = None
        self.log_worker = None
        self.case_load_worker = None
        self._log_tick = 0
        self.server_health = None
        self.available_templates = ["right"]
        self.available_seg_modes = ["ensemble", "2d", "3d_fullres"]
        self.default_seg_mode = "ensemble"
        self.seg_mode = "ensemble"
        self.pending = False
        self.closing = False
        self.selected_labels = [True] * 5
        self.opacity_labels = [70] * 5
        self.subject_actors = {}
        self.coverage_actors = {}
        self.roi20_actors = {}
        self.surface_mode = "segmentation"
        self.slice_actors = {}
        self.slice_stacks = {}
        self.crosshair_actors = {}
        self.cursor_3d_actor = None
        self.template_overlays = {}
        self.patient_overlays = {}
        self.template_bone_overlays = {}
        self.patient_bone_overlays = {}
        self.template_3d_actors = {}
        self.registration_done = False
        self.metrics = None
        self.summary = None
        self.result_files = {}
        self.coverage_manifest = None
        self.registration_qc = None
        self.seg_modify_dialog = seg_modify_dialog(self)
        self.seg_modify_dialog.setting_applied.connect(self.apply_modify_settings)
        self.seg_modify_dialog.settings_changed.connect(self.preview_modify_settings)
        self.thickness_views = ThicknessViews(self)
        self.create_menu()

        frame = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(frame)
        layout.setContentsMargins(4, 2, 4, 2)
        layout.setSpacing(2)
        self.progress_panel = ProgressPanel(self)

        controls = QtWidgets.QHBoxLayout()
        controls.setContentsMargins(2, 0, 2, 0)
        self.case_label = QtWidgets.QLabel("当前文件：未加载")
        self.case_label.setMinimumWidth(0)
        self.case_label.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        controls.addWidget(self.case_label, 1)
        controls.addWidget(QtWidgets.QLabel("膝关节侧别"))
        self.side = KneeSideSwitch()
        self.side.setChecked(True)  # Default to right knee until /health indicates left template
        controls.addWidget(self.side)
        self.server_status_label = QtWidgets.QLabel("服务检测中…")
        self.server_status_label.setStyleSheet("color: #a6adb7; padding: 0 8px;")
        controls.addWidget(self.server_status_label)
        self.case_status = QtWidgets.QLabel("就绪")
        controls.addWidget(self.case_status)
        self.cartilage_check = QtWidgets.QCheckBox("分析时叠加软骨")
        self.cartilage_check.toggled.connect(self.render_surface)

        layout.addLayout(controls)
        self.display_settings = DisplaySettingsWidget(self)
        self.display_settings.surface_changed.connect(self.render_surface)
        self.display_settings.surface_mode_changed.connect(self.set_surface_mode)
        self.display_settings.bone_contour_changed.connect(self.update_bone_contours)
        self.display_settings.crosshair_changed.connect(self.update_crosshair_visibility)
        self.display_settings.template_changed.connect(self.update_template_overlay)
        self.display_settings.patient_changed.connect(self.update_patient_overlay)
        self.display_settings.install_sections(self.seg_modify_dialog, self.cartilage_check)
        self.view_grid = ViewGrid(self)
        self.view_grid.slice_changed.connect(self.change_slice)
        self.view_grid.slice_clicked.connect(self.on_slice_clicked)
        self.view_grid.point3d_clicked.connect(self.on_point3d_clicked)
        self.view_grid.window_level_dragged.connect(self.on_window_level_dragged)
        self.view_grid.zoom_requested.connect(self.zoom_view)
        self.view_grid.fit_requested.connect(self.fit_view)
        self.view_grid.layout_changed.connect(self._on_view_layout_changed)
        body = QtWidgets.QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(4)
        body.addWidget(self.view_grid, 1)
        body.addWidget(self.display_settings, 0)
        layout.addLayout(body, 1)
        layout.addWidget(self.progress_panel)
        self.statusBar().hide()
        self.setCentralWidget(frame)
        self._register_clinical_shortcuts()
        self.progress = None
        self.elapsed = QElapsedTimer()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_progress)
        self.status_text = "就绪，请打开 MRI"
        self.initialized = False
        self.update_actions()
        QTimer.singleShot(100, self.refresh_server_health)

    def refresh_server_health(self):
        if self.health_worker is not None and self.health_worker.isRunning():
            return
        self.health_worker = HealthCheckWorker(server_url=self.server_url, parent=self)
        self.health_worker.health_ready.connect(self.on_health_ready)
        self.health_worker.health_failed.connect(self.on_health_failed)
        self.health_worker.finished.connect(self.on_health_finished)
        self.health_worker.start()

    def on_health_ready(self, info):
        self.server_health = info
        templates = info.get("available_templates")
        if isinstance(templates, list):
            self.available_templates = templates
        seg = info.get("segmentation") or {}
        modes = seg.get("available_modes")
        if isinstance(modes, list) and modes:
            self.available_seg_modes = modes
        if seg.get("default_mode"):
            self.default_seg_mode = seg["default_mode"]
            self.seg_mode = self.default_seg_mode
        if self.case_id is None and not self.pending and self.available_templates == ["right"]:
            self.side.setChecked(True)
        device = str(info.get("device", "unknown")).upper()
        gpu_name = info.get("gpu_name")
        dev_text = f"{device} ({gpu_name})" if gpu_name else device
        tmpl_text = "/".join("右" if t == "right" else "左" for t in self.available_templates) or "无"
        self.server_status_label.setText(f"已连接 · {dev_text} · 模板:{tmpl_text}")
        self.server_status_label.setStyleSheet("color: #2dbe50; padding: 0 8px;")
        self.server_status_label.setToolTip(
            f"服务器：{self.server_url}\n可用分割模式：{', '.join(self.available_seg_modes)}\n默认模式：{self.default_seg_mode}"
        )

    def on_health_failed(self, error):
        self.server_health = None
        self.server_status_label.setText("服务未连接")
        self.server_status_label.setStyleSheet("color: #f59e42; padding: 0 8px;")
        self.server_status_label.setToolTip(f"无法连接 {self.server_url}：{error}")

    def on_health_finished(self):
        if self.health_worker is not None:
            old = self.health_worker
            self.health_worker = None
            old.deleteLater()

    def create_menu(self):
        icons=QtWidgets.QStyle
        entries=[
            ("open","打开文件",self.open_raw_nii_gz,icons.SP_DialogOpenButton,"打开 MRI"),
            ("analysis","分析",self.show_analysis_dialog,icons.SP_MediaPlay,"一键分析或选择分割、配准、计算指标"),
            ("display","侧栏设置",self.show_display_settings,icons.SP_FileDialogContentsView,"显示或收起右侧显示设置栏"),
            ("metrics","指标报告",self.show_metrics,icons.SP_FileDialogDetailedView,"查看分区指标"),
            ("thickness","3D 厚度/分区",self.thickness_views.show,icons.SP_DesktopIcon,"查看三维软骨厚度、20 亚区划分与分区 FCL"),
            ("resume","继续等待",self.resume_task,icons.SP_MediaSkipForward,"继续等待 / 重取结果"),
            ("retry","重新提交",self.retry_task,icons.SP_BrowserReload,"确认原任务失败后重新提交"),
            ("qc","配准质控",self.show_qc,icons.SP_DialogApplyButton,"查看配准质控"),
            ("history","历史/本地",self.open_history_dialog,icons.SP_DirHomeIcon,"加载服务端历史病例或本地离线结果目录"),
            ("template","载入模板",self.open_template_overlay,icons.SP_DirOpenIcon,"载入当前病例的已有配准标签"),
            ("reset","恢复默认",self.default_back,icons.SP_DialogResetButton,"恢复显示默认设置"),
            ("shortcuts","快捷键",self.show_shortcuts_dialog,icons.SP_DialogHelpButton,"查看鼠标与键盘快捷键指南 (F1)"),
        ]
        self.actions=make_toolbar(self,entries)
        # Internal step actions retain the existing prerequisite logic.
        for key in ("seg","reg","morph"):
            self.actions[key]=QtWidgets.QAction(self)

    def show_analysis_dialog(self):
        self.update_actions()
        enabled = {operation: self.actions[key].isEnabled() for operation, key in
                   (("analysis", "analysis"), ("segmentation", "seg"),
                    ("registration", "reg"), ("morphometry", "morph"))}
        dialog = AnalysisDialog(
            enabled,
            self.side.currentData(),
            self,
            available_templates=self.available_templates,
            available_seg_modes=self.available_seg_modes,
            default_seg_mode=self.default_seg_mode,
        )
        if dialog.exec_() == QtWidgets.QDialog.Accepted and dialog.operation:
            self.start_operation(dialog.operation, seg_mode=dialog.seg_mode)
        dialog.deleteLater()

    def busy(self):
        return self.worker is not None and self.worker.isRunning()

    def update_actions(self):
        busy = self.busy()
        self.actions["thickness"].setEnabled(bool(self.thickness_views.windows) and not busy)
        self.actions["open"].setEnabled(not busy)
        self.actions["display"].setEnabled(True)
        self.actions["display"].setChecked(self.display_settings.isVisible())
        self.actions["analysis"].setEnabled(self.current_volume is not None and not busy and not self.pending)
        self.actions["seg"].setEnabled(self.current_volume is not None and not busy and not self.pending)
        self.actions["reg"].setEnabled(self.current_seg_volume is not None and not busy and not self.pending)
        self.actions["morph"].setEnabled(self.registration_done and not busy and not self.pending)
        self.actions["metrics"].setEnabled(self.metrics is not None)
        has_analysis = bool(self.roi20_actors or self.coverage_actors)
        self.display_settings.set_mode_availability(bool(self.roi20_actors), bool(self.coverage_actors))
        self.display_settings.bone_contour_check.setEnabled(bool(self.patient_bone_overlays or self.template_bone_overlays))
        self.cartilage_check.setEnabled(has_analysis)
        self.display_settings.template_check.setEnabled(bool(self.template_overlays))
        self.display_settings.patient_check.setEnabled(bool(self.patient_overlays))
        self.display_settings.patient_opacity.setEnabled(bool(self.patient_overlays))
        self.display_settings.template_opacity.setEnabled(bool(self.template_overlays))
        self.display_settings.template_3d_check.setEnabled(bool(self.template_3d_actors))
        self.display_settings.template_3d_opacity.setEnabled(bool(self.template_3d_actors))
        self.actions["history"].setEnabled(not busy and self.case_load_worker is None)
        self.actions["template"].setEnabled(self.current_volume is not None and not busy and not self.pending)
        self.actions["resume"].setEnabled(bool(self.task_id) and self.pending and not busy)
        self.actions["retry"].setEnabled(bool(self.operation) and self.pending and not busy)
        if hasattr(self, "toolbar_widget_actions"):
            if "resume" in self.toolbar_widget_actions:
                self.toolbar_widget_actions["resume"].setVisible(bool(self.task_id) and self.pending)
            if "retry" in self.toolbar_widget_actions:
                self.toolbar_widget_actions["retry"].setVisible(bool(self.operation) and self.pending)
        self.actions["qc"].setEnabled(self.registration_qc is not None)
        self.side.setEnabled(not busy and self.case_id is None and not self.pending)
        self.seg_modify_dialog.set_busy(busy or self.pending or self.current_volume is None)
        self.case_status.setText("处理中" if busy else ("待处理 / 可恢复" if self.pending else ("已完成" if self.metrics is not None else "就绪")))

    def open_raw_nii_gz(self):
        if self.busy():
            return
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "选择 MRI", "", "NIfTI (*.nii.gz *.nii)")
        if not path:
            return
        if self.pending:
            answer = QtWidgets.QMessageBox.question(self, "切换病例", "旧任务可能仍在服务器运行。切换后本窗口不再跟踪它，是否继续？")
            if answer != QtWidgets.QMessageBox.Yes:
                return
        try:
            volume = vtk_loader.load_volume(path)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "读取失败", str(exc))
            return
        self.thickness_views.clear()
        self.current_nii_path, self.current_volume = path, volume
        self.case_label.setText("当前文件：" + Path(path).name)
        self.case_label.setToolTip(str(path))
        self.on_phase(0, "已加载 MRI，选择左右膝后可一键分析")
        self.case_id = self.task_id = self.operation = None
        self.pending = False
        self.side.setChecked(self.available_templates == ["right"])
        self.current_seg_volume = None
        self.registration_done = False
        self.metrics = self.summary = self.coverage_manifest = None
        self.result_files = {}
        self.registration_qc = None
        self.subject_actors.clear()
        self.coverage_actors.clear()
        self.roi20_actors.clear()
        self.surface_mode = "segmentation"
        self.display_settings.set_mode_availability(False, False)
        self.display_settings.set_surface_mode("segmentation")
        self.clear_template_overlay()
        self.clear_patient_overlay()
        self.view_grid.ren_3d.RemoveAllViewProps()
        self.view_grid.vtk_widget.GetRenderWindow().Render()
        self.slice_actors = vtk_loader.create_slice_actors(volume)
        self.slice_stacks = {}
        self.crosshair_actors = vtk_loader.create_crosshair_actors(self.slice_actors)
        self.cursor_3d_actor = vtk_loader.create_3d_cursor_actor()
        for key, actor in self.slice_actors.items():
            renderer = self.view_grid.renderers[key]
            renderer.RemoveAllViewProps()
            stack = vtk.vtkImageStack()
            actor.GetProperty().SetLayerNumber(0)
            stack.AddImage(actor)
            stack.SetActiveLayer(0)
            self.slice_stacks[key] = stack
            renderer.AddViewProp(stack)
            if key in self.crosshair_actors:
                for line_actor in self.crosshair_actors[key]:
                    renderer.AddActor(line_actor)
            vtk_loader.fit_slice_camera(renderer, actor, self.view_grid.widgets[key])
            self.view_grid.widgets[key].GetRenderWindow().Render()
        self.view_grid.ren_3d.AddActor(self.cursor_3d_actor)
        self.statusBar().showMessage(f"已加载：{Path(path).name}；请选择左右膝")
        self.reset_slice_positions()
        QTimer.singleShot(0, self._fit_visible_slice_views)
        self.update_actions()

    def _register_clinical_shortcuts(self):
        self._shortcuts = []

        def _bind(seq, fn):
            sc = QtWidgets.QShortcut(QKeySequence(seq), self)
            sc.setContext(Qt.WindowShortcut)
            sc.activated.connect(fn)
            self._shortcuts.append(sc)

        # Layout & view (Mimics / ITK-SNAP)
        _bind(Qt.Key_Space, self.toggle_maximize_active_shortcut)
        _bind(Qt.Key_Escape, self._restore_grid_shortcut)
        _bind("Ctrl+F", self.fit_all_views_shortcut)
        _bind("R", self.fit_all_views_shortcut)
        _bind("Ctrl++", lambda: self.zoom_view(self.view_grid.hovered_or_active_key(), 1.25))
        _bind("Ctrl+=", lambda: self.zoom_view(self.view_grid.hovered_or_active_key(), 1.25))
        _bind("Ctrl+-", lambda: self.zoom_view(self.view_grid.hovered_or_active_key(), 0.8))
        _bind("Ctrl+0", self.reset_window_level_shortcut)
        _bind("Ctrl+I", self.reset_window_level_shortcut)

        # Crosshair & slice navigation (ITK-SNAP + Mimics 3D arrow orbit)
        for key, direction in (
            (Qt.Key_Left, "left"),
            (Qt.Key_Right, "right"),
            (Qt.Key_Up, "up"),
            (Qt.Key_Down, "down"),
        ):
            _bind(key, lambda d=direction: self.navigate_arrow_shortcut(d, step=1))
            _bind(f"Shift+{QKeySequence(key).toString()}", lambda d=direction: self.navigate_arrow_shortcut(d, step=5))
        _bind(Qt.Key_PageUp, lambda: self.step_slice_shortcut("next", 1))
        _bind(Qt.Key_PageDown, lambda: self.step_slice_shortcut("prev", 1))
        _bind("Shift+PgUp", lambda: self.step_slice_shortcut("next", 5))
        _bind("Shift+PgDown", lambda: self.step_slice_shortcut("prev", 5))
        _bind("]", lambda: self.step_slice_shortcut("next", 1))
        _bind("[", lambda: self.step_slice_shortcut("prev", 1))
        _bind(Qt.Key_Home, lambda: self.step_slice_shortcut("first", 1))
        _bind(Qt.Key_End, lambda: self.step_slice_shortcut("last", 1))
        _bind("X", self.toggle_crosshair_shortcut)
        _bind("Shift+X", self.toggle_crosshair_shortcut)
        _bind("C", self.center_crosshair_shortcut)

        # Layer visibility & opacity (ITK-SNAP)
        _bind("S", lambda: self.display_settings.patient_check.setChecked(not self.display_settings.patient_check.isChecked()))
        _bind("A", lambda: self._adjust_slider(self.display_settings.patient_opacity, -10))
        _bind("D", lambda: self._adjust_slider(self.display_settings.patient_opacity, +10))
        _bind("W", self.toggle_template_layer_shortcut)
        _bind("Q", lambda: self._adjust_template_opacity(-10))
        _bind("E", lambda: self._adjust_template_opacity(+10))
        _bind("B", lambda: self.display_settings.bone_contour_check.setChecked(not self.display_settings.bone_contour_check.isChecked()))

        # 3D mode quick switches & common actions
        _bind("1", lambda: self._switch_surface_mode_shortcut("roi20"))
        _bind("2", lambda: self._switch_surface_mode_shortcut("coverage"))
        _bind("3", lambda: self._switch_surface_mode_shortcut("segmentation"))
        _bind("Ctrl+O", lambda: self.open_raw_nii_gz() if self.actions["open"].isEnabled() else None)
        _bind("Ctrl+R", lambda: self.show_metrics() if self.actions["metrics"].isEnabled() else None)
        _bind(Qt.Key_F1, self.show_shortcuts_dialog)

    def _adjust_slider(self, slider, delta):
        if slider.isEnabled():
            slider.setValue(max(slider.minimum(), min(slider.maximum(), slider.value() + int(delta))))

    def _adjust_template_opacity(self, delta):
        self._adjust_slider(self.display_settings.template_opacity, delta)
        self._adjust_slider(self.display_settings.template_3d_opacity, delta)

    def toggle_template_layer_shortcut(self):
        target = not (self.display_settings.template_check.isChecked() or self.display_settings.template_3d_check.isChecked())
        if self.display_settings.template_check.isEnabled():
            self.display_settings.template_check.setChecked(target)
        if self.display_settings.template_3d_check.isEnabled():
            self.display_settings.template_3d_check.setChecked(target)

    def _switch_surface_mode_shortcut(self, mode):
        if mode == "roi20" and not self.roi20_actors:
            return
        if mode == "coverage" and not self.coverage_actors:
            return
        self.display_settings.set_surface_mode(mode, emit_signal=True)

    def toggle_maximize_active_shortcut(self):
        key = self.view_grid.hovered_or_active_key()
        self.view_grid.toggle_maximize(key)

    def fit_all_views_shortcut(self):
        for k in ("3d", "x", "y", "z"):
            self.fit_view(k)

    def reset_window_level_shortcut(self):
        if not self.slice_actors:
            return
        vtk_loader.reset_slice_window_level(self.slice_actors)
        for key in ("x", "y", "z"):
            if key in self.view_grid.widgets:
                self.view_grid.widgets[key].GetRenderWindow().Render()
        self.progress_panel.pipeline_label.setText("已重置 MRI 窗宽窗位（Ctrl+I / Ctrl+0）")

    def on_window_level_dragged(self, dx, dy):
        res = vtk_loader.adjust_slice_window_level(self.slice_actors, dx, dy)
        if res is None:
            return
        new_w, new_l = res
        for key in ("x", "y", "z"):
            if key in self.view_grid.widgets:
                self.view_grid.widgets[key].GetRenderWindow().Render()
        self.view_grid.cursor_label.setText(f"窗宽 (W): {new_w:.1f}  |  窗位 (L): {new_l:.1f}  （Ctrl+I 重置）")

    def navigate_arrow_shortcut(self, direction, step=1):
        key = self.view_grid.hovered_or_active_key()
        if key == "3d":
            vtk_loader.nudge_3d_camera(self.view_grid.ren_3d, direction, step_deg=5.0 * step if step > 1 else 10.0)
            self.view_grid.vtk_widget.GetRenderWindow().Render()
            return
        if self.current_volume is None or not self.slice_actors:
            return
        new_vox = step_voxel_in_view(key, direction, self.current_slice_indices(), self.current_volume.shape, step=step)
        self.set_all_slice_indices(*new_vox)

    def step_slice_shortcut(self, direction, step=1):
        if self.current_volume is None or not self.slice_actors:
            return
        key = self.view_grid.hovered_or_active_key()
        if key == "3d":
            key = "z"
        new_vox = step_voxel_in_view(key, direction, self.current_slice_indices(), self.current_volume.shape, step=step)
        self.set_all_slice_indices(*new_vox)

    def center_crosshair_shortcut(self):
        if self.current_volume is None or not self.slice_actors:
            return
        indices = self.current_slice_indices()
        for axis in ("x", "y", "z"):
            vtk_loader.center_slice_camera_on_voxel(
                self.view_grid.renderers[axis], axis, self.current_volume, indices
            )
            self.view_grid.widgets[axis].GetRenderWindow().Render()
        self.progress_panel.pipeline_label.setText("已将三视图居中对齐到当前十字线（C）")

    def toggle_crosshair_shortcut(self):
        new_state = not self.display_settings.crosshair_check.isChecked()
        self.display_settings.crosshair_check.setChecked(new_state)
        state_txt = "已显示" if new_state else "已隐藏"
        self.progress_panel.pipeline_label.setText(f"十字线{state_txt}（X 显隐 · C 居中）")

    def show_shortcuts_dialog(self):
        dlg = ShortcutsDialog(self)
        dlg.exec_()
        dlg.deleteLater()

    def _restore_grid_shortcut(self):
        if self.view_grid.maximized_key is not None:
            self.view_grid.restore_grid()

    def zoom_view(self, key, factor):
        if key not in self.view_grid.renderers:
            return
        if key != "3d" and key not in self.slice_actors:
            return
        vtk_loader.zoom_camera(
            self.view_grid.renderers[key], factor, is_3d=(key == "3d")
        )
        self.view_grid.widgets[key].GetRenderWindow().Render()

    def fit_view(self, key):
        if key not in self.view_grid.renderers:
            return
        renderer = self.view_grid.renderers[key]
        if key == "3d":
            renderer.ResetCamera()
            renderer.ResetCameraClippingRange()
        elif key in self.slice_actors:
            vtk_loader.fit_slice_camera(
                renderer, self.slice_actors[key], self.view_grid.widgets[key]
            )
        self.view_grid.widgets[key].GetRenderWindow().Render()

    def _fit_visible_slice_views(self):
        if not self.slice_actors:
            return
        for key, actor in self.slice_actors.items():
            panel = self.view_grid.panels.get(key)
            if panel is not None and not panel.isVisible():
                continue
            vtk_loader.fit_slice_camera(
                self.view_grid.renderers[key], actor, self.view_grid.widgets[key]
            )
            self.view_grid.widgets[key].GetRenderWindow().Render()

    def _on_view_layout_changed(self, _maximized_key):
        QTimer.singleShot(0, self._fit_visible_slice_views)

    def current_slice_indices(self):
        return (
            self.view_grid.slice_sliders["x"].value(),
            self.view_grid.slice_sliders["y"].value(),
            self.view_grid.slice_sliders["z"].value(),
        )

    def _update_single_slice(self, axis, index):
        overlays = [
            actor for actor in (
                self.template_overlays.get(axis),
                self.patient_overlays.get(axis),
                self.patient_bone_overlays.get(axis),
                self.template_bone_overlays.get(axis),
            ) if actor is not None
        ]
        vtk_loader.set_slice_index(
            self.current_volume, axis, index, self.slice_actors[axis], overlays
        )
        total = self.current_volume.shape[{"x": 0, "y": 1, "z": 2}[axis]]
        self.view_grid.slice_labels[axis].setText(f"{index + 1} / {total}")

    def update_crosshair_positions(self, render=False):
        if self.current_volume is None:
            return
        indices = self.current_slice_indices()
        visible = self.display_settings.crosshair_check.isChecked()
        self.view_grid.crosshair_enabled = visible
        vtk_loader.update_crosshair_actors(
            self.crosshair_actors, self.current_volume, indices, visible=visible
        )
        vtk_loader.update_3d_cursor_actor(
            self.cursor_3d_actor,
            self.current_volume,
            indices,
            visible=visible and bool(self.subject_actors or self.coverage_actors or self.roi20_actors),
        )
        world_ras = voxel_to_world_ras(indices, self.current_volume.affine)
        intensity = vtk_loader.sample_volume_voxel(self.current_volume, indices)
        seg_label = None
        if self.current_seg_volume is not None:
            val = vtk_loader.sample_volume_voxel(self.current_seg_volume, indices)
            if val is not None:
                seg_label = int(round(val))
        self.view_grid.cursor_label.setText(
            format_cursor_readout(indices, world_ras, intensity=intensity, seg_label=seg_label)
        )
        if render:
            for widget in self.view_grid.widgets.values():
                widget.GetRenderWindow().Render()

    def update_crosshair_visibility(self, *_):
        self.update_crosshair_positions(render=True)

    def set_all_slice_indices(self, ix, iy, iz):
        if self.current_volume is None or not self.slice_actors:
            return
        targets = {"x": int(ix), "y": int(iy), "z": int(iz)}
        for axis, idx in targets.items():
            slider = self.view_grid.slice_sliders[axis]
            idx = max(slider.minimum(), min(slider.maximum(), idx))
            slider.blockSignals(True)
            slider.setValue(idx)
            slider.blockSignals(False)
            self._update_single_slice(axis, idx)
        self.update_crosshair_positions(render=True)

    def on_slice_clicked(self, axis, dx, dy):
        if self.current_volume is None or axis not in self.view_grid.renderers:
            return
        plane_uv = vtk_loader.display_to_slice_plane(self.view_grid.renderers[axis], dx, dy)
        if plane_uv is None:
            return
        voxel = reslice_plane_to_voxel(
            axis,
            plane_uv[0],
            plane_uv[1],
            self.current_slice_indices(),
            self.current_volume.shape,
            self.current_volume.spacing,
        )
        if voxel is not None:
            self.set_all_slice_indices(*voxel)

    def on_point3d_clicked(self, dx, dy):
        if self.current_volume is None:
            return
        picker = vtk.vtkCellPicker()
        picker.SetTolerance(0.005)
        if picker.Pick(dx, dy, 0.0, self.view_grid.ren_3d) == 0:
            return
        pos = picker.GetPickPosition()
        voxel = world_ras_to_voxel(pos, self.current_volume.affine, self.current_volume.shape)
        if voxel is not None:
            self.set_all_slice_indices(*voxel)
        actor = picker.GetActor()
        if self.surface_mode == "roi20" and actor is not None and hasattr(actor, "_roi_arrays"):
            extra = format_pick_readout(picker.GetCellId(), actor._roi_arrays, self.thickness_views.regional_fcl)
            self.view_grid.cursor_label.setText(self.view_grid.cursor_label.text() + "  ||  " + extra)

    def change_slice(self, axis, index):
        if self.current_volume is None or axis not in self.slice_actors:
            return
        self._update_single_slice(axis, index)
        self.update_crosshair_positions(render=True)

    def reset_slice_positions(self):
        if self.current_volume is None:
            return
        for axis, slider in self.view_grid.slice_sliders.items():
            total = self.current_volume.shape[{"x": 0, "y": 1, "z": 2}[axis]]
            slider.blockSignals(True)
            slider.setRange(0, total - 1)
            slider.setValue(total // 2)
            slider.setEnabled(True)
            slider.blockSignals(False)
            self._update_single_slice(axis, total // 2)
        self.update_crosshair_positions(render=True)

    def show_display_settings(self):
        visible = not self.display_settings.isVisible()
        self.display_settings.setVisible(visible)
        self.actions["display"].setChecked(visible)
        if visible:
            self.seg_modify_dialog.set_settings(self.selected_labels, self.opacity_labels)
            self.seg_modify_dialog.set_has_segmentation(self.current_seg_volume is not None)
        QTimer.singleShot(0, self._fit_visible_slice_views)

    def set_surface_mode(self, mode):
        self.surface_mode = mode
        self.render_surface()

    def show_modify_dialog(self):
        self.display_settings.setVisible(True)
        self.actions["display"].setChecked(True)
        self.seg_modify_dialog.set_settings(self.selected_labels, self.opacity_labels)
        self.seg_modify_dialog.set_has_segmentation(self.current_seg_volume is not None)

    def preview_modify_settings(self, selected, opacity):
        self.selected_labels, self.opacity_labels = selected.copy(), opacity.copy()
        if self.subject_actors or self.coverage_actors or self.roi20_actors:
            self.render_surface()

    def apply_modify_settings(self, selected, opacity):
        self.selected_labels, self.opacity_labels = selected.copy(), opacity.copy()
        if self.subject_actors:
            self.render_surface()
        else:
            self.start_operation("segmentation")

    def start_operation(self, operation, resume=False, seg_mode=None):
        if self.busy() or not self.current_nii_path:
            return
        if self.pending and not resume:
            return
        side = self.side.currentData()
        if side is None:
            QtWidgets.QMessageBox.information(self, "选择左右膝", "请先选择实际的左右膝。")
            return
        if operation in {"registration", "morphometry", "analysis"} and side not in self.available_templates:
            side_cn = "右膝" if side == "right" else "左膝"
            avail_cn = "、".join("右膝" if t == "right" else "左膝" for t in self.available_templates) or "无"
            QtWidgets.QMessageBox.information(
                self, "模板未配置",
                f"当前选择{side_cn}，但服务器当前仅配置了【{avail_cn}】健康模板。若影像侧别不同，请在上传前切换；否则需先配置对应模板。",
            )
            return
        if seg_mode is not None:
            self.seg_mode = seg_mode
        elif not resume:
            self.seg_mode = self.default_seg_mode
        if operation == "registration" and not self.case_id:
            return
        if operation == "morphometry" and not self.registration_done:
            return
        if not resume:
            self.thickness_views.clear()
            self.task_id = None
            if operation == "segmentation":
                self.clear_patient_overlay()
                self.current_seg_volume = None
                self.subject_actors.clear()
            # Hide obsolete metrics/geometry before any recomputation.
            self.coverage_actors.clear()
            self.roi20_actors.clear()
            self.metrics = self.summary = self.coverage_manifest = None
            self.result_files = {}
            if operation in {"segmentation", "registration"}:
                self.clear_template_overlay()
                self.registration_done = False
                self.registration_qc = None
            self.rebuild_scene()
        self.operation = operation
        self.pending = True
        self.worker = AnalysisWorker(
            operation=operation, file_path=self.current_nii_path,
            knee_side=side, case_id=self.case_id,
            task_id=self.task_id if resume else None,
            seg_mode=self.seg_mode if not resume else None,
            save_dir=str(Path(__file__).resolve().parent / "cache"),
            server_url=self.server_url, parent=self,
        )
        self.worker.case_created.connect(self.on_case_created)
        self.worker.task_created.connect(self.on_task_created)
        self.worker.status_changed.connect(self.on_status)
        self.worker.phase_changed.connect(self.on_phase)
        self.worker.result_ready.connect(self.on_result)
        self.worker.failed.connect(self.on_failed)
        self.worker.waiting_stopped.connect(self.on_stopped)
        self.worker.finished.connect(self.on_worker_finished)

        # 每次真正启动任务时才创建进度框
        if self.progress is not None:
            self.progress.deleteLater()

        self.progress = TaskProgressDialog(self)
        self.progress.canceled.connect(self.stop_waiting)
        self.on_phase(0, "正在恢复查询" if resume else "准备开始")

        self.status_text = "正在连接服务器…"
        self.elapsed.start()
        self.update_progress()
        self.progress.show()
        self.timer.start(1000)
        self.worker.start()
        self.update_actions()

    def on_case_created(self, value):
        self.case_id = value

    def on_task_created(self, value):
        self.task_id = value

    def on_status(self, text):
        self.status_text = text
        self.statusBar().showMessage(text)
        self.progress_panel.pipeline_label.setText(text)
        self.update_progress()

    def on_phase(self, value, text):
        self.progress_panel.pipeline_label.setText(text)
        self.progress_panel.pipeline_bar.setValue(value)
        self.progress_panel.pipeline_bar.setVisible(0 < value < 5)
        if getattr(self, "progress", None) is not None:
            self.progress.setValue(value)

    def update_progress(self):

        if self.progress is None:
            return

        seconds = self.elapsed.elapsed() // 1000 if self.elapsed.isValid() else 0
        self.progress_panel.elapsed_label.setText(f"已用 {seconds//60:02d}:{seconds%60:02d}")
        self.progress.setLabelText(f"{self.status_text}\n已用时间：{seconds//60:02d}:{seconds%60:02d}\n停止等待不会取消服务器计算。")
        self._log_tick += 1
        if (
            self.task_id
            and self.progress.is_log_visible()
            and self._log_tick % 3 == 1
            and (self.log_worker is None or not self.log_worker.isRunning())
        ):
            self.log_worker = TaskLogWorker(self.task_id, server_url=self.server_url, parent=self)
            self.log_worker.log_ready.connect(self._on_log_ready)
            self.log_worker.finished.connect(self._on_log_finished)
            self.log_worker.start()

    def _on_log_ready(self, text):
        if self.progress is not None:
            self.progress.set_log_text(text)

    def _on_log_finished(self):
        if self.log_worker is not None:
            old = self.log_worker
            self.log_worker = None
            old.deleteLater()

    def stop_waiting(self):
        if self.busy():
            self.worker.stop_waiting()
            self.statusBar().showMessage("正在停止本地等待，等待当前网络请求返回…")

    def on_stopped(self):
        self.status_text = "已停止等待；服务器任务可能仍在运行，可点击继续等待"
        self.progress_panel.pipeline_label.setText(self.status_text)
        self.progress_panel.pipeline_bar.setFormat("已停止本地等待")

    def on_failed(self, error):
        self.status_text = "任务或结果加载失败；可继续查询原任务，或确认失败后重新提交"
        self.progress_panel.pipeline_label.setText("处理失败，详情见弹窗；可重取结果或重新提交")
        self.progress_panel.pipeline_bar.setFormat("处理失败")
        QtWidgets.QMessageBox.warning(self, "处理失败", error)

    def resume_task(self):
        if self.task_id:
            self.start_operation(self.operation, resume=True)

    def retry_task(self):
        answer = QtWidgets.QMessageBox.question(self, "确认重新提交", "请先确认原任务已失败。若只是网络中断，请优先继续等待，避免重复计算。仍要重新提交吗？")
        if answer == QtWidgets.QMessageBox.Yes:
            self.pending = False
            self.start_operation(self.operation)

    def on_result(self, result):
        if result["case_id"] != self.case_id:
            return
        try:
            operation = result["operation"]
            if operation not in {"segmentation", "registration", "morphometry", "analysis"}:
                raise ValueError("未知任务类型")
            if operation in {"segmentation", "analysis"}:
                volume = vtk_loader.load_volume(result["files"]["segmentation"], self.current_volume, labels=True)
                actors = vtk_loader.create_surface_actors(volume)
                if not actors:
                    raise ValueError("分割结果中没有可显示的组织")
                self.current_seg_volume, self.subject_actors = volume, actors
                self.load_patient_overlay(volume)
                self.coverage_actors = {}
                self.registration_done = False
                self.registration_qc = None
            if operation in {"registration", "analysis"}:
                qc = json.loads(Path(result["files"]["qc"]).read_text(encoding="utf-8"))
                self.load_template_overlay(result["files"]["registration"])
                self.registration_qc = qc
                self.registration_done = True
            if operation in {"morphometry", "analysis"}:
                manifest = json.loads(Path(result["files"]["coverage_manifest"]).read_text(encoding="utf-8"))
                if manifest.get("coordinate_system") != "NIfTI RAS" or manifest.get("units") != "mm":
                    raise ValueError("分析网格坐标约定不兼容；需要 NIfTI RAS / mm")
                actors = vtk_loader.load_coverage_actors(
                    result["files"]["bone_coverage"],
                )
                self.coverage_actors = actors
                self.roi20_actors = vtk_loader.load_roi20_actors(
                    result["files"].get("femur_thickness"),
                    result["files"].get("tibia_thickness"),
                )
                self.metrics = result["metrics"]
                self.summary = result.get("summary")
                self.result_files.update(result.get("files", {}))
                self.coverage_manifest = manifest
                self.thickness_views.load(result["files"])
                self.surface_mode = "roi20" if self.roi20_actors else "coverage"
                self.display_settings.set_mode_availability(bool(self.roi20_actors), bool(self.coverage_actors))
                self.display_settings.set_surface_mode(self.surface_mode)
                self.cartilage_check.setChecked(False)
            self.rebuild_scene()
            if operation in {"segmentation", "analysis"}:
                self.view_grid.ren_3d.ResetCamera()
            self.view_grid.ren_3d.ResetCameraClippingRange()
            self.view_grid.vtk_widget.GetRenderWindow().Render()
            self.seg_modify_dialog.set_has_segmentation(True)
            self.pending = False
            self.task_id = None
            self.status_text = {
                "segmentation": "分割已显示，可继续配准",
                "registration": "配准完成：紫色为模板软骨参考，可调整叠加不透明度",
                "morphometry": "计算完成：已展示 20 亚区三维划分（可在右侧切换覆盖/分割模型）",
                "analysis": "全流程完成：已展示 20 亚区三维划分与定量指标，可点击“指标报告”查看",
            }[result["operation"]]
            self.on_phase(5, self.status_text)
            if operation in {"morphometry", "analysis"}:
                self.thickness_views.show()
        except Exception as exc:
            self.on_failed(str(exc))

    def rebuild_scene(self):
        self.view_grid.ren_3d.RemoveAllViewProps()
        for actor in (list(self.subject_actors.values()) + list(self.coverage_actors.values())
                      + list(self.roi20_actors.values()) + list(self.template_3d_actors.values())):
            self.view_grid.ren_3d.AddActor(actor)
        if self.cursor_3d_actor is not None:
            self.view_grid.ren_3d.AddActor(self.cursor_3d_actor)
        self.update_crosshair_positions(render=False)
        self.render_surface()

    def clear_template_overlay(self):
        for actor in self.template_3d_actors.values():
            self.view_grid.ren_3d.RemoveActor(actor)
        self.template_3d_actors = {}
        for key, actor in self.template_overlays.items():
            if key in self.slice_stacks:
                self.slice_stacks[key].RemoveImage(actor)
        self.template_overlays = {}
        for key, actor in self.template_bone_overlays.items():
            if key in self.slice_stacks:
                self.slice_stacks[key].RemoveImage(actor)
        self.template_bone_overlays = {}
        self.update_template_overlay()
        self.render_surface()

    def clear_patient_overlay(self):
        for key, actor in self.patient_overlays.items():
            if key in self.slice_stacks:
                self.slice_stacks[key].RemoveImage(actor)
        self.patient_overlays = {}
        for key, actor in self.patient_bone_overlays.items():
            if key in self.slice_stacks:
                self.slice_stacks[key].RemoveImage(actor)
        self.patient_bone_overlays = {}
        self.update_patient_overlay()

    def load_patient_overlay(self, volume):
        overlays = vtk_loader.create_patient_overlays(volume, self.slice_actors)
        bone_overlays = vtk_loader.create_bone_contour_overlays(volume, self.slice_actors, (0.96, 0.65, 0.14), 3)
        self.clear_patient_overlay()
        self.patient_overlays = overlays
        self.patient_bone_overlays = bone_overlays
        for key, actor in overlays.items():
            self.slice_stacks[key].AddImage(actor)
        for key, actor in bone_overlays.items():
            self.slice_stacks[key].AddImage(actor)
        self.display_settings.patient_check.setChecked(True)
        self.update_patient_overlay()
        self.update_bone_contours()

    def update_patient_overlay(self, *_):
        opacity = self.display_settings.patient_opacity.value() / 100
        self.display_settings.patient_opacity_text.setText(f"{self.display_settings.patient_opacity.value()}%")
        for actor in self.patient_overlays.values():
            actor.SetVisibility(self.display_settings.patient_check.isChecked())
            actor.GetProperty().SetOpacity(opacity)
        for key in self.slice_stacks:
            self.view_grid.widgets[key].GetRenderWindow().Render()

    def update_bone_contours(self, *_):
        visible = self.display_settings.bone_contour_check.isChecked()
        for actor in list(self.patient_bone_overlays.values()) + list(self.template_bone_overlays.values()):
            actor.SetVisibility(visible)
        for key in self.slice_stacks:
            self.view_grid.widgets[key].GetRenderWindow().Render()

    def load_template_overlay(self, path):
        volume = vtk_loader.load_volume(path, self.current_volume, labels=True)
        overlays = vtk_loader.create_template_overlays(volume, self.slice_actors)
        bone_overlays = vtk_loader.create_bone_contour_overlays(volume, self.slice_actors, (0.0, 0.85, 1.0), 4)
        actors_3d = vtk_loader.create_template_cartilage_actors(volume)
        self.clear_template_overlay()
        self.template_3d_actors = actors_3d
        self.template_overlays = overlays
        self.template_bone_overlays = bone_overlays
        for key, actor in overlays.items():
            self.slice_stacks[key].AddImage(actor)
        for key, actor in bone_overlays.items():
            self.slice_stacks[key].AddImage(actor)
        self.display_settings.template_check.setChecked(True)
        self.display_settings.template_3d_check.setChecked(True)
        self.update_template_overlay()
        self.update_bone_contours()
        self.rebuild_scene()
        if not self.subject_actors and not self.coverage_actors and not self.roi20_actors:
            self.view_grid.ren_3d.ResetCamera()
        self.view_grid.ren_3d.ResetCameraClippingRange()
        self.view_grid.vtk_widget.GetRenderWindow().Render()

    def update_template_overlay(self, *_):
        opacity = self.display_settings.template_opacity.value() / 100
        self.display_settings.template_opacity_text.setText(f"{self.display_settings.template_opacity.value()}%")
        for key, actor in self.template_overlays.items():
            actor.SetVisibility(self.display_settings.template_check.isChecked())
            actor.GetProperty().SetOpacity(opacity)
        for key in self.slice_stacks:
            self.view_grid.widgets[key].GetRenderWindow().Render()

    def open_template_overlay(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "选择当前病例的 warped_template_seg.nii.gz（已配准标签）", "", "NIfTI (*.nii.gz)")
        if not path:
            return
        try:
            self.load_template_overlay(path)
            self.update_actions()
            self.statusBar().showMessage("已载入模板软骨参考；请确认标签来自当前病例的配准结果")
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "模板叠加失败", str(exc))

    def render_surface(self, *_):
        opacity = self.display_settings.template_3d_opacity.value() / 100
        self.display_settings.template_3d_opacity_text.setText(f"{self.display_settings.template_3d_opacity.value()}%")
        for actor in self.template_3d_actors.values():
            actor.SetVisibility(self.display_settings.template_3d_check.isChecked())
            actor.GetProperty().SetOpacity(opacity)
        if self.surface_mode == "roi20" and self.roi20_actors:
            active_mode = "roi20"
        elif self.surface_mode == "coverage" and self.coverage_actors:
            active_mode = "coverage"
        else:
            active_mode = "segmentation"
        analysis = active_mode in ("roi20", "coverage")
        self.display_settings.set_mode_availability(bool(self.roi20_actors), bool(self.coverage_actors))
        for label, actor in self.subject_actors.items():
            # Hide preview bone while metric bone is shown: no duplicate surfaces.
            visible = self.selected_labels[label-1]
            if analysis:
                visible = visible and label not in (1, 3) and self.cartilage_check.isChecked()
            actor.SetVisibility(visible)
            actor.GetProperty().SetOpacity(self.opacity_labels[label-1] / 100)
        for label, actor in self.coverage_actors.items():
            actor.SetVisibility(active_mode == "coverage" and self.selected_labels[label-1])
            actor.GetProperty().SetOpacity(1.0)
        for label, actor in self.roi20_actors.items():
            actor.SetVisibility(active_mode == "roi20" and self.selected_labels[label-1])
            actor.GetProperty().SetOpacity(1.0)
        if hasattr(self, "view_grid"):
            self.view_grid.vtk_widget.GetRenderWindow().Render()

    def open_history_dialog(self):
        if self.busy() or self.case_load_worker is not None:
            return
        dialog = HistoryDialog(self.server_url, self)
        accepted = dialog.exec_() == QtWidgets.QDialog.Accepted
        srv_case = dialog.selected_server_case
        local_bundle = dialog.selected_local_bundle
        dialog.deleteLater()
        if not accepted:
            return
        if srv_case is not None:
            self.load_server_case(srv_case)
        elif local_bundle is not None:
            self.load_case_bundle(local_bundle, server_bound=False)

    def load_server_case(self, case_info):
        if self.pending:
            ans = QtWidgets.QMessageBox.question(self, "切换病例", "旧任务可能仍在服务器运行，切换后不再跟踪。继续？")
            if ans != QtWidgets.QMessageBox.Yes:
                return
        self.on_phase(0, "正在从服务端加载历史病例…")
        cache_dir = str(Path(__file__).resolve().parent / "cache")
        self.case_load_worker = CaseDownloadWorker(
            case_info, save_dir=cache_dir, server_url=self.server_url, parent=self
        )
        self.case_load_worker.progress.connect(lambda msg: self.on_phase(0, msg))
        self.case_load_worker.bundle_ready.connect(lambda b: self.load_case_bundle(b, server_bound=True))
        self.case_load_worker.failed.connect(lambda err: QtWidgets.QMessageBox.warning(self, "加载失败", err))
        self.case_load_worker.finished.connect(self._on_case_load_finished)
        self.case_load_worker.start()
        self.update_actions()

    def _on_case_load_finished(self):
        if self.case_load_worker is not None:
            old = self.case_load_worker
            self.case_load_worker = None
            old.deleteLater()
        self.update_actions()

    def load_case_bundle(self, bundle, server_bound=False):
        try:
            mri_path = bundle.get("mri_path")
            files = bundle.get("files") or {}
            if not mri_path and "segmentation" not in files:
                raise ValueError("所选目录既没有原始 MRI 也没有分割文件，无法加载三维视图")

            self.thickness_views.clear()
            self.pending = False
            self.task_id = None
            self.operation = None
            self.case_id = bundle.get("case_id") if server_bound else None
            self.current_nii_path = mri_path
            side = bundle.get("knee_side") or "right"
            self.side.setChecked(side == "right")
            self.current_seg_volume = None
            self.registration_done = False
            self.registration_qc = bundle.get("qc")
            self.metrics = bundle.get("metrics")
            self.summary = bundle.get("summary")
            self.result_files = dict(files)
            self.coverage_manifest = None
            self.subject_actors.clear()
            self.coverage_actors.clear()
            self.roi20_actors.clear()
            self.surface_mode = "segmentation"
            self.clear_template_overlay()
            self.clear_patient_overlay()

            ref_path = mri_path or files["segmentation"]
            volume = vtk_loader.load_volume(ref_path, labels=(not mri_path))
            self.current_volume = volume
            tag = "服务端历史" if server_bound else "本地离线"
            self.case_label.setText(f"[{tag}] {bundle.get('filename') or bundle.get('case_id')}")
            self.case_label.setToolTip(str(ref_path))

            self.slice_actors = vtk_loader.create_slice_actors(volume)
            self.slice_stacks = {}
            self.crosshair_actors = vtk_loader.create_crosshair_actors(self.slice_actors)
            self.cursor_3d_actor = vtk_loader.create_3d_cursor_actor()
            for key, actor in self.slice_actors.items():
                renderer = self.view_grid.renderers[key]
                renderer.RemoveAllViewProps()
                stack = vtk.vtkImageStack()
                actor.GetProperty().SetLayerNumber(0)
                stack.AddImage(actor)
                stack.SetActiveLayer(0)
                self.slice_stacks[key] = stack
                renderer.AddViewProp(stack)
                if key in self.crosshair_actors:
                    for line_actor in self.crosshair_actors[key]:
                        renderer.AddActor(line_actor)
                vtk_loader.fit_slice_camera(renderer, actor, self.view_grid.widgets[key])
                self.view_grid.widgets[key].GetRenderWindow().Render()
            self.reset_slice_positions()
            QTimer.singleShot(0, self._fit_visible_slice_views)

            if "segmentation" in files:
                seg_vol = vtk_loader.load_volume(files["segmentation"], self.current_volume, labels=True)
                actors = vtk_loader.create_surface_actors(seg_vol)
                self.current_seg_volume, self.subject_actors = seg_vol, actors
                self.load_patient_overlay(seg_vol)
            if "registration" in files:
                self.load_template_overlay(files["registration"])
                self.registration_done = True
            if bundle.get("has_coverage"):
                manifest = json.loads(Path(files["coverage_manifest"]).read_text(encoding="utf-8"))
                self.coverage_actors = vtk_loader.load_coverage_actors(
                    files["bone_coverage"],
                )
                self.coverage_manifest = manifest
                self.display_settings.coverage_check.setChecked(True)
                self.cartilage_check.setChecked(False)
            if bundle.get("has_thickness"):
                self.thickness_views.load(files)
                self.roi20_actors = vtk_loader.load_roi20_actors(
                    files.get("femur_thickness"),
                    files.get("tibia_thickness"),
                )
            if self.roi20_actors:
                self.surface_mode = "roi20"
            elif self.coverage_actors:
                self.surface_mode = "coverage"
            else:
                self.surface_mode = "segmentation"
            self.display_settings.set_mode_availability(bool(self.roi20_actors), bool(self.coverage_actors))
            self.display_settings.set_surface_mode(self.surface_mode)
            self.cartilage_check.setChecked(False)

            self.rebuild_scene()
            self.view_grid.ren_3d.ResetCamera()
            self.view_grid.ren_3d.ResetCameraClippingRange()
            self.view_grid.vtk_widget.GetRenderWindow().Render()
            self.seg_modify_dialog.set_has_segmentation(self.current_seg_volume is not None)
            self.on_phase(5, f"已加载{tag}病例：{bundle.get('filename')}")
            self.update_actions()
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "加载病例失败", str(exc))

    def default_back(self):
        self.view_grid.restore_grid()
        self.display_settings.crosshair_check.setChecked(True)
        self.display_settings.patient_check.setChecked(True)
        self.display_settings.patient_opacity.setValue(40)
        self.display_settings.bone_contour_check.setChecked(False)
        vtk_loader.reset_slice_window_level(self.slice_actors)
        self.reset_slice_positions()
        for key, renderer in self.view_grid.renderers.items():
            if key == "3d":
                renderer.ResetCamera()
            elif key in self.slice_actors:
                vtk_loader.fit_slice_camera(renderer, self.slice_actors[key], self.view_grid.widgets[key])
            self.view_grid.widgets[key].GetRenderWindow().Render()
        self.selected_labels, self.opacity_labels = [True]*5, [70]*5
        self.seg_modify_dialog.set_settings(self.selected_labels, self.opacity_labels)
        default_mode = "roi20" if self.roi20_actors else ("coverage" if self.coverage_actors else "segmentation")
        self.surface_mode = default_mode
        self.display_settings.set_surface_mode(default_mode)
        self.cartilage_check.setChecked(False)
        self.display_settings.template_check.setChecked(True)
        self.display_settings.template_opacity.setValue(40)
        self.display_settings.template_3d_check.setChecked(True)
        self.display_settings.template_3d_opacity.setValue(35)
        self.render_surface()

    def show_metrics(self):
        if self.metrics is None:
            return
        dialog = MetricsDialog(
            self.metrics,
            self,
            summary=self.summary,
            case_id=self.case_id,
            server_url=self.server_url,
            local_files=self.result_files,
        )
        dialog.exec_()
        dialog.deleteLater()

    def show_qc(self):
        if self.registration_qc is None:
            return
        dialog = QcDialog(self.registration_qc, self)
        dialog.exec_()
        dialog.deleteLater()

    def on_worker_finished(self):
        self.timer.stop()
        self.progress.hide()
        old = self.worker
        self.worker = None
        old.deleteLater()
        self.statusBar().showMessage(self.status_text)
        self.progress_panel.pipeline_label.setText(self.status_text)
        self.update_actions()
        if self.closing:
            QTimer.singleShot(0, self.close)

    def showEvent(self, event):
        super().showEvent(event)
        if not self.initialized:
            for widget in self.view_grid.widgets.values():
                widget.GetRenderWindow().GetInteractor().Initialize()
                widget.GetRenderWindow().Render()
            self.initialized = True

    def closeEvent(self, event):
        if self.busy():
            self.closing = True
            self.stop_waiting()
            event.ignore()
            return
        self.timer.stop()
        if self.health_worker is not None and self.health_worker.isRunning():
            self.health_worker.wait(2000)
        if self.log_worker is not None and self.log_worker.isRunning():
            self.log_worker.wait(2000)
        if self.case_load_worker is not None and self.case_load_worker.isRunning():
            self.case_load_worker.stop()
            self.case_load_worker.wait(2000)
        for widget in self.view_grid.widgets.values():
            widget.Finalize()
        self.thickness_views.clear()
        event.accept()


if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)

    ##添加应用图标
    assets_dir = Path(__file__).resolve().parent / "assets"
    icon_path = assets_dir / "app_icon.ico"
    if not icon_path.is_file():
        icon_path = assets_dir / "app_icon.png"
    if icon_path.is_file():
        app.setWindowIcon(QIcon(str(icon_path)))

    window = NiftiSurfaceViewer()
    window.setWindowTitle("BoneAnchor · 膝关节 MRI 形态分析与软骨缺损")
    window.resize(1360, 880)
    window.showMaximized()
    sys.exit(app.exec_())
