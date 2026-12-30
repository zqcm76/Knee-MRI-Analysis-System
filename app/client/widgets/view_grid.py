from PyQt5 import QtWidgets
from PyQt5.QtCore import QEvent, QObject, Qt, pyqtSignal
from PyQt5.QtGui import QCursor

import vtkmodules.all as vtk
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor


_VTK_BLOCKED_KEYS = {
    Qt.Key_Q, Qt.Key_E, Qt.Key_W, Qt.Key_S, Qt.Key_A, Qt.Key_D,
    Qt.Key_R, Qt.Key_C, Qt.Key_X, Qt.Key_B, Qt.Key_P,
    Qt.Key_1, Qt.Key_2, Qt.Key_3, Qt.Key_Space,
    Qt.Key_Left, Qt.Key_Right, Qt.Key_Up, Qt.Key_Down,
    Qt.Key_PageUp, Qt.Key_PageDown, Qt.Key_Home, Qt.Key_End,
    Qt.Key_BracketLeft, Qt.Key_BracketRight,
}


_HEADER_BTN_STYLE = """
QToolButton {
    background: #34383e;
    border: 1px solid #454a54;
    border-radius: 3px;
    color: #d8dce2;
    font-size: 9pt;
    padding: 0px;
}
QToolButton:hover {
    border-color: #f59e42;
    color: #f59e42;
}
QToolButton:checked {
    background: #4a4034;
    border-color: #f59e42;
    color: #f59e42;
}
"""

_AXIS_ACCENT = {
    "3d": "#d8dce2",
    "z": "#38bdf8",
    "x": "#f59e42",
    "y": "#34d399",
}


def _qt_to_vtk_display(widget, event):
    """Convert Qt widget event coordinates to HiDPI-aware VTK display coordinates."""
    rw_w, rw_h = widget.GetRenderWindow().GetSize()
    w = max(1, widget.width())
    h = max(1, widget.height())
    dx = event.x() * (rw_w / w)
    dy = rw_h - 1.0 - event.y() * (rw_h / h)
    return float(dx), float(dy)


class _SliceInteractionFilter(QObject):
    """ITK-SNAP/Mimics 2D controls: LMB crosshair, RMB W/L, Ctrl+RMB zoom, MMB pan, Wheel slice."""

    def __init__(self, view_grid, axis, slider, widget, parent=None):
        super().__init__(parent)
        self.view_grid = view_grid
        self.axis = axis
        self.slider = slider
        self.widget = widget
        self._dragging = False
        self._wl_dragging = False
        self._zoom_dragging = False
        self._last_pos = None

    def eventFilter(self, obj, event):
        etype = event.type()
        if etype in (QEvent.Enter, QEvent.MouseButtonPress, QEvent.Wheel):
            self.view_grid.last_active_key = self.axis

        if etype == QEvent.KeyPress and event.key() in _VTK_BLOCKED_KEYS:
            return True

        if etype == QEvent.Wheel and self.slider.isEnabled():
            delta = event.angleDelta().y()
            if delta != 0:
                mods = event.modifiers()
                if mods & Qt.ControlModifier:
                    factor = 1.2 if delta > 0 else (1.0 / 1.2)
                    self.view_grid.zoom_requested.emit(self.axis, factor)
                    return True
                step_mag = 5 if (mods & Qt.ShiftModifier) else 1
                step = step_mag if delta > 0 else -step_mag
                new_val = max(
                    self.slider.minimum(),
                    min(self.slider.maximum(), self.slider.value() + step),
                )
                self.slider.setValue(new_val)
                return True

        if etype == QEvent.MouseButtonDblClick and event.button() == Qt.LeftButton and event.modifiers() == Qt.NoModifier:
            self.view_grid.toggle_maximize(self.axis)
            return True

        # Right-button drag: plain = Window/Level (Mimics/PACS); Ctrl+RMB = smooth Zoom (Mimics)
        if etype == QEvent.MouseButtonPress and event.button() == Qt.RightButton:
            mods = event.modifiers()
            if mods == Qt.NoModifier and self.slider.isEnabled():
                self._wl_dragging = True
                self._zoom_dragging = False
                self._last_pos = event.pos()
                return True
            if (mods & Qt.ControlModifier) and self.slider.isEnabled():
                self._zoom_dragging = True
                self._wl_dragging = False
                self._last_pos = event.pos()
                return True

        if etype == QEvent.MouseMove and (self._wl_dragging or self._zoom_dragging) and (event.buttons() & Qt.RightButton):
            if self._last_pos is not None:
                dx = float(event.x() - self._last_pos.x())
                dy = float(event.y() - self._last_pos.y())
                self._last_pos = event.pos()
                if self._wl_dragging:
                    self.view_grid.window_level_dragged.emit(dx, dy)
                elif self._zoom_dragging and abs(dy) > 0:
                    factor = max(0.5, min(2.0, 1.012 ** (-dy)))
                    self.view_grid.zoom_requested.emit(self.axis, factor)
            return True

        if etype == QEvent.MouseButtonRelease and event.button() == Qt.RightButton:
            if self._wl_dragging or self._zoom_dragging:
                self._wl_dragging = False
                self._zoom_dragging = False
                self._last_pos = None
                return True

        # Left-button drag/click: crosshair positioning (ITK-SNAP). Shift+LMB / MMB fall through to VTK Pan.
        if self.slider.isEnabled():
            if (
                etype == QEvent.MouseButtonPress
                and event.button() == Qt.LeftButton
                and event.modifiers() == Qt.NoModifier
            ):
                self._dragging = True
                dx, dy = _qt_to_vtk_display(self.widget, event)
                self.view_grid.slice_clicked.emit(self.axis, dx, dy)
                return True
            if (
                etype == QEvent.MouseMove
                and self._dragging
                and (event.buttons() & Qt.LeftButton)
            ):
                dx, dy = _qt_to_vtk_display(self.widget, event)
                self.view_grid.slice_clicked.emit(self.axis, dx, dy)
                return True
            if (
                etype == QEvent.MouseButtonRelease
                and event.button() == Qt.LeftButton
                and self._dragging
            ):
                self._dragging = False
                return True
        elif self._dragging and etype == QEvent.MouseButtonRelease:
            self._dragging = False
        return super().eventFilter(obj, event)


class _View3DPickFilter(QObject):
    """Track active 3D view, intercept Ctrl+LMB MPR pick, and block destructive VTK default keys."""

    def __init__(self, view_grid, widget, parent=None):
        super().__init__(parent)
        self.view_grid = view_grid
        self.widget = widget

    def eventFilter(self, obj, event):
        etype = event.type()
        if etype in (QEvent.Enter, QEvent.MouseButtonPress, QEvent.Wheel):
            self.view_grid.last_active_key = "3d"
        if etype == QEvent.KeyPress and event.key() in _VTK_BLOCKED_KEYS:
            return True
        if (
            etype == QEvent.MouseButtonPress
            and event.button() == Qt.LeftButton
            and (event.modifiers() & Qt.ControlModifier)
        ):
            dx, dy = _qt_to_vtk_display(self.widget, event)
            self.view_grid.point3d_clicked.emit(dx, dy)
            return True
        return super().eventFilter(obj, event)


class ViewGrid(QtWidgets.QWidget):
    slice_changed = pyqtSignal(str, int)
    slice_clicked = pyqtSignal(str, float, float)
    point3d_clicked = pyqtSignal(float, float)
    window_level_dragged = pyqtSignal(float, float)
    zoom_requested = pyqtSignal(str, float)
    fit_requested = pyqtSignal(str)
    layout_changed = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.crosshair_enabled = True
        self.maximized_key = None
        self.last_active_key = "z"
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        grid = QtWidgets.QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(4)
        grid.setRowStretch(0, 1)
        grid.setRowStretch(1, 1)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        layout.addLayout(grid, 1)
        self.grid_layout = grid
        self.panels = {}
        self.widgets = {}
        self.renderers = {}
        self.slice_sliders = {}
        self.slice_labels = {}
        self.max_buttons = {}
        self._wheel_filters = []

        for key, title, row, col in (
            ("3d", "三维模型 / 20 亚区与软骨覆盖", 0, 0),
            ("z", "轴位切片 (Axial · Z)", 0, 1),
            ("x", "矢状位切片 (Sagittal · X)", 1, 0),
            ("y", "冠状位切片 (Coronal · Y)", 1, 1),
        ):
            panel = QtWidgets.QFrame(self)
            panel.setStyleSheet(
                "QFrame#ViewPanel { background: #191b1e; border: 1px solid #3a3f47; border-radius: 4px; }"
            )
            panel.setObjectName("ViewPanel")
            box = QtWidgets.QVBoxLayout(panel)
            box.setContentsMargins(1, 1, 1, 1)
            box.setSpacing(0)

            header = QtWidgets.QWidget(panel)
            header.setFixedHeight(24)
            header.setStyleSheet("background: #292c31; border-top-left-radius: 3px; border-top-right-radius: 3px;")
            hlay = QtWidgets.QHBoxLayout(header)
            hlay.setContentsMargins(6, 0, 3, 0)
            hlay.setSpacing(3)

            title_lbl = QtWidgets.QLabel(title, header)
            title_lbl.setStyleSheet(
                f"color: {_AXIS_ACCENT[key]}; font-size: 9pt; font-weight: bold; background: transparent; border: none;"
            )
            hlay.addWidget(title_lbl, 1)

            def _make_btn(text, tip, width=22, checkable=False):
                btn = QtWidgets.QToolButton(header)
                btn.setText(text)
                btn.setToolTip(tip)
                btn.setFixedSize(width, 20)
                btn.setCheckable(checkable)
                btn.setStyleSheet(_HEADER_BTN_STYLE)
                return btn

            btn_in = _make_btn("＋", "放大视图 (Ctrl+滚轮 / Ctrl+右键上拖 / Ctrl++)")
            btn_in.clicked.connect(lambda checked=False, k=key: self.zoom_requested.emit(k, 1.25))
            btn_out = _make_btn("－", "缩小视图 (Ctrl+滚轮 / Ctrl+右键下拖 / Ctrl+-)")
            btn_out.clicked.connect(lambda checked=False, k=key: self.zoom_requested.emit(k, 0.8))
            btn_fit = _make_btn("适应", "适应窗口 / 重置视角 (Ctrl+F / R)", width=34)
            btn_fit.clicked.connect(lambda checked=False, k=key: self.fit_requested.emit(k))
            btn_max = _make_btn("⛶", "最大化当前视图 / 恢复四视图 (Space / Esc)", width=24, checkable=True)
            btn_max.clicked.connect(lambda checked=False, k=key: self.toggle_maximize(k))
            hlay.addWidget(btn_in)
            hlay.addWidget(btn_out)
            hlay.addWidget(btn_fit)
            hlay.addWidget(btn_max)
            self.max_buttons[key] = btn_max
            box.addWidget(header)

            widget = QVTKRenderWindowInteractor(panel)
            view_row = QtWidgets.QHBoxLayout()
            view_row.setContentsMargins(0, 0, 0, 0)
            view_row.setSpacing(2)
            view_row.addWidget(widget, 1)
            box.addLayout(view_row, 1)

            if key != "3d":
                slice_row = QtWidgets.QVBoxLayout()
                slice_row.setContentsMargins(0, 4, 2, 2)
                slice_row.setSpacing(2)
                slider = QtWidgets.QSlider(Qt.Vertical)
                slider.setFixedWidth(18)
                slider.setStyleSheet("""
                    QSlider::groove:vertical { width: 4px; background: #41464e; border-radius: 2px; }
                    QSlider::handle:vertical { height: 14px; margin: 0 -4px;
                        background: #f59e42; border-radius: 6px; }
                    QSlider::handle:vertical:disabled { background: #646a73; }
                """)
                slider.setRange(0, 0)
                slider.setEnabled(False)
                slider.setSingleStep(1)
                slider.setToolTip("拖动或滚轮浏览切片；Ctrl+滚轮缩放")
                label = QtWidgets.QLabel("—")
                label.setAlignment(Qt.AlignCenter)
                label.setStyleSheet("color: #a6adb7; font-size: 8pt;")
                slice_row.addWidget(slider, 1, Qt.AlignHCenter)
                slice_row.addWidget(label)
                view_row.addLayout(slice_row)
                self.slice_sliders[key] = slider
                self.slice_labels[key] = label
                slider.valueChanged.connect(lambda value, axis=key: self.slice_changed.emit(axis, value))
                wf = _SliceInteractionFilter(self, key, slider, widget, widget)
                widget.installEventFilter(wf)
                self._wheel_filters.append(wf)
            else:
                pf = _View3DPickFilter(self, widget, widget)
                widget.installEventFilter(pf)
                self._wheel_filters.append(pf)

            renderer = vtk.vtkRenderer()
            renderer.SetBackground(0.09, 0.09, 0.10)
            widget.GetRenderWindow().AddRenderer(renderer)
            if key == "3d":
                widget.GetRenderWindow().SetAlphaBitPlanes(1)
                widget.GetRenderWindow().SetMultiSamples(0)
                renderer.SetUseDepthPeeling(True)
                renderer.SetMaximumNumberOfPeels(100)
                renderer.SetOcclusionRatio(0.1)
            style = vtk.vtkInteractorStyleTrackballCamera() if key == "3d" else vtk.vtkInteractorStyleImage()
            widget.GetRenderWindow().GetInteractor().SetInteractorStyle(style)
            self.panels[key] = panel
            self.widgets[key], self.renderers[key] = widget, renderer
            grid.addWidget(panel, row, col)

        self.vtk_widget = self.widgets["3d"]
        self.ren_3d = self.renderers["3d"]
        self.cursor_label = QtWidgets.QLabel(
            "左键定位 · 中键平移 · 右键调窗 · Ctrl+右键/滚轮缩放 · 滚轮切层 · Space 最大化 · S/W 显隐叠加 · A/D & Q/E 不透明度 · F1 快捷键"
        )
        self.cursor_label.setStyleSheet("color: #a6adb7; font-size: 8.5pt; padding: 1px 4px;")
        layout.addWidget(self.cursor_label)

    def hovered_or_active_key(self):
        global_pos = QCursor.pos()
        for k, panel in self.panels.items():
            if panel.isVisible():
                local_pos = panel.mapFromGlobal(global_pos)
                if panel.rect().contains(local_pos):
                    return k
        if self.maximized_key in self.panels:
            return self.maximized_key
        if self.last_active_key in self.panels:
            return self.last_active_key
        return "z"

    def toggle_maximize(self, key):
        if self.maximized_key == key:
            self.restore_grid()
            return
        if key not in self.panels:
            return
        self.maximized_key = key
        for k, panel in self.panels.items():
            panel.setVisible(k == key)
            btn = self.max_buttons[k]
            btn.setChecked(k == key)
            btn.setText("❐" if k == key else "⛶")
        self.layout_changed.emit(key)

    def restore_grid(self):
        if self.maximized_key is None and all(p.isVisible() for p in self.panels.values()):
            return
        self.maximized_key = None
        for k, panel in self.panels.items():
            panel.setVisible(True)
            btn = self.max_buttons[k]
            btn.setChecked(False)
            btn.setText("⛶")
        self.layout_changed.emit("")
