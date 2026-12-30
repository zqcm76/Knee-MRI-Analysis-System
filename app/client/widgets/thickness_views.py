"""Two independent VTK dialogs sharing one physical thickness scale."""
import json
from pathlib import Path
import numpy as np
from PyQt5 import QtWidgets
from PyQt5.QtCore import QEvent, QObject, Qt, QTimer
from PyQt5.QtGui import QKeySequence
import vtkmodules.all as vtk
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor
from vtkmodules.util.numpy_support import vtk_to_numpy, numpy_to_vtk

if __package__:
    from ..case_loader import (
        ROIS,
        fcl_severity_rgb,
        format_pick_readout,
        roi20_palette,
        roi_zh,
        thickness_palette_rgb,
    )
    from ..vtk_loader import nudge_3d_camera
else:
    from case_loader import (
        ROIS,
        fcl_severity_rgb,
        format_pick_readout,
        roi20_palette,
        roi_zh,
        thickness_palette_rgb,
    )
    from vtk_loader import nudge_3d_camera


_BLOCKED_VTK_KEYS = {
    Qt.Key_Q, Qt.Key_E, Qt.Key_W, Qt.Key_S, Qt.Key_P,
    Qt.Key_R, Qt.Key_1, Qt.Key_2, Qt.Key_3,
    Qt.Key_Left, Qt.Key_Right, Qt.Key_Up, Qt.Key_Down,
}


class _BlockVtkKeysFilter(QObject):
    def eventFilter(self, obj, event):
        if event.type() == QEvent.KeyPress and event.key() in _BLOCKED_VTK_KEYS:
            return True
        return super().eventFilter(obj, event)

_MODE_BTN_STYLE = """
QPushButton {
    background: #34383e;
    color: #e8eaed;
    border: 1px solid #41464e;
    border-radius: 4px;
    padding: 4px 10px;
}
QPushButton:hover { border-color: #f59e42; }
QPushButton:checked {
    background: #4a4034;
    border: 1px solid #f59e42;
    color: #f59e42;
    font-weight: bold;
}
QPushButton:disabled {
    background: #292c31;
    color: #858b94;
    border-color: #363a40;
}
"""

def read_mesh(path, bone_label):
    reader = vtk.vtkXMLPolyDataReader()
    if not Path(path).is_file(): raise ValueError(f"厚度文件不存在：{path}")
    reader.SetFileName(str(path)); reader.Update()
    poly = vtk.vtkPolyData(); poly.DeepCopy(reader.GetOutput())
    n = poly.GetNumberOfCells()
    if reader.GetErrorCode() or not n or poly.GetNumberOfPolys() != n:
        raise ValueError("厚度模型为空或不是表面面片")
    arrays = {}
    for name in ("coverage_class","bone_label","thickness_mm","thickness_valid"):
        arr = poly.GetCellData().GetArray(name)
        if arr is None or arr.GetNumberOfComponents()!=1 or arr.GetNumberOfTuples()!=n:
            raise ValueError(f"缺少或无效的面片属性：{name}")
        arrays[name] = vtk_to_numpy(arr).copy()
    c,t,valid = arrays["coverage_class"],arrays["thickness_mm"],arrays["thickness_valid"]
    if not np.isin(c,[0,1,2]).all() or not np.isin(valid,[0,1]).all() or not (arrays["bone_label"]==bone_label).all():
        raise ValueError("厚度模型分类或骨标签无效")
    if not np.isfinite(vtk_to_numpy(poly.GetPoints().GetData())).all():
        raise ValueError("模型坐标无效")
    if np.any((valid==1) & (~np.isfinite(t) | (t<0))):
        raise ValueError("有效厚度包含非法数值")
    optional = ("roi_id","fcl_percent","fcl_valid","roi_candidate_count")
    present = [poly.GetCellData().GetArray(name) is not None for name in optional]
    if any(present) and not all(present): raise ValueError("FCL 属性不完整")
    if all(present):
        for name in optional:
            arr=poly.GetCellData().GetArray(name)
            if arr.GetNumberOfComponents()!=1 or arr.GetNumberOfTuples()!=n:
                raise ValueError("FCL 属性数量错误")
            arrays[name]=vtk_to_numpy(arr).copy()
        f=arrays["fcl_percent"];fv=arrays["fcl_valid"]
        if not np.isin(fv,[0,1]).all() or np.any((fv==1)&(~np.isfinite(f)|(f<0)|(f>100))):
            raise ValueError("FCL 百分比无效")
        if not np.isin(arrays["roi_id"],range(21)).all(): raise ValueError("分区编号无效")
    return poly,arrays

def thickness_rgb(fraction):
    """Non-red sequential colormap for thickness: deep blue -> blue -> teal -> green -> yellow."""
    return thickness_palette_rgb(fraction)


def colors_for(arrays, maximum):
    c,t,valid = arrays["coverage_class"],arrays["thickness_mm"],arrays["thickness_valid"]
    colors = np.tile(np.array([180,180,180],np.uint8),(len(c),1))
    colors[c==2] = [0,0,0]
    colors[(c==1)&(valid==0)] = [170,70,210]
    ok = (c==1)&(valid==1)
    colors[ok] = thickness_rgb(t[ok]/maximum)
    return colors


def colors_for_roi20(arrays):
    """Categorical 20-subregion coloring (non-red; gray for unassessed bone)."""
    roi_id = np.asarray(arrays["roi_id"], dtype=np.int32)
    palette = roi20_palette()
    return palette[np.clip(roi_id, 0, 20)]


def colors_for_fcl(arrays):
    """Severity ramp for regional FCL (0-100%): green -> yellow -> orange -> crimson."""
    c = arrays["coverage_class"]
    valid = arrays["fcl_valid"]
    colors = np.tile(np.array([180, 180, 180], np.uint8), (len(c), 1))
    colors[(c != 0) & (valid == 0)] = [170, 70, 210]
    ok = (c != 0) & (valid == 1)
    colors[ok] = fcl_severity_rgb(arrays["fcl_percent"][ok] / 100.0)
    return colors

class ThicknessWindow(QtWidgets.QDialog):
    def __init__(self, name, poly, arrays, manager, parent):
        super().__init__(parent, Qt.Window)
        self.setAttribute(Qt.WA_DeleteOnClose, False)
        self._disposed = False
        self.name,self.poly,self.arrays,self.manager = name,poly,arrays,manager
        self.setWindowTitle(("股骨" if name=="femur" else "胫骨")+"软骨分析")
        self.resize(700, 700)
        layout=QtWidgets.QVBoxLayout(self)
        row=QtWidgets.QHBoxLayout()
        self.mode_group = QtWidgets.QButtonGroup(self)
        self.mode_group.setExclusive(True)
        self.mode_buttons = {}
        for mode_key, title, enabled in (
            ("thickness", "软骨厚度", True),
            ("roi20", "20 亚区划分", manager.fcl_available),
            ("fcl", "分区 FCL", manager.fcl_available),
        ):
            btn = QtWidgets.QPushButton(title, self)
            btn.setCheckable(True)
            btn.setEnabled(enabled)
            btn.setStyleSheet(_MODE_BTN_STYLE)
            if not enabled:
                btn.setToolTip("旧结果需重新计算，才有 20 亚区与 FCL 数据")
            btn.clicked.connect(lambda checked=False, mk=mode_key: manager.set_mode(mk))
            self.mode_group.addButton(btn)
            row.addWidget(btn)
            self.mode_buttons[mode_key] = btn
        row.addSpacing(8)
        self.scale_label=QtWidgets.QLabel("统一色标上限 (mm)")
        row.addWidget(self.scale_label)
        self.maximum=QtWidgets.QDoubleSpinBox();self.maximum.setRange(.1,1000);self.maximum.setDecimals(2)
        self.maximum.setValue(manager.maximum);row.addWidget(self.maximum)
        row.addStretch()
        reset = QtWidgets.QPushButton("恢复视角")
        row.addWidget(reset)
        screenshot_btn = QtWidgets.QPushButton("保存截图")
        screenshot_btn.clicked.connect(self.save_screenshot)
        row.addWidget(screenshot_btn)
        layout.addLayout(row)
        self.thickness_note = "薄：深蓝 → 蓝 → 青绿 → 绿 → 黄：厚　黑：估计全层缺损　灰：未评估　紫：厚度无效"
        note=QtWidgets.QLabel(self.thickness_note)
        note.setWordWrap(True);layout.addWidget(note)
        self.note=note

        # Directly visible 2x5 Chinese subregion legend/FCL panel (no dropdown)
        self.roi_panel = QtWidgets.QFrame(self)
        self.roi_panel.setStyleSheet(
            "QFrame { background: #292c31; border: 1px solid #41464e; border-radius: 4px; }"
        )
        roi_grid = QtWidgets.QGridLayout(self.roi_panel)
        roi_grid.setContentsMargins(8, 6, 8, 6)
        roi_grid.setHorizontalSpacing(10)
        roi_grid.setVerticalSpacing(4)
        palette = roi20_palette()
        rids = list(range(1, 11)) if name == "femur" else list(range(11, 21))
        for idx, rid in enumerate(rids):
            entry = manager.regional_fcl.get(str(rid)) or {}
            raw_name = entry.get("name") or (ROIS[rid - 1] if 1 <= rid <= len(ROIS) else f"分区 {rid}")
            zh_name = roi_zh(raw_name)
            fcl_val = entry.get("fcl_percent")
            fcl_txt = "" if fcl_val is None else f" {fcl_val:.1f}%"
            r, g, b = (int(palette[rid][0]), int(palette[rid][1]), int(palette[rid][2]))
            cell = QtWidgets.QLabel(
                f'<span style="color:rgb({r},{g},{b})">■</span> {zh_name}'
                f'<span style="color:#a6adb7">{fcl_txt}</span>'
            )
            cell.setTextFormat(Qt.RichText)
            cell.setStyleSheet("border: none; font-size: 8.5pt; color: #e8eaed;")
            roi_grid.addWidget(cell, idx // 5, idx % 5)
        self.roi_panel.hide()
        layout.addWidget(self.roi_panel)
        layout.addWidget(QtWidgets.QLabel("快捷键：1/2/3 切换模式 · 方向键旋转 · R / Ctrl+F 恢复视角 · Ctrl+S 截图"))
        self.widget=QVTKRenderWindowInteractor(self);layout.addWidget(self.widget,1)
        self._key_filter = _BlockVtkKeysFilter(self.widget)
        self.widget.installEventFilter(self._key_filter)
        self.pick_label = QtWidgets.QLabel("提示：悬停或点击 3D 表面查看 ROI、局部厚度与亚区 FCL")
        self.pick_label.setStyleSheet(
            "background: #292c31; color: #e8eaed; border: 1px solid #41464e; "
            "border-radius: 4px; padding: 6px 10px;"
        )
        layout.addWidget(self.pick_label)
        self.renderer=vtk.vtkRenderer();self.renderer.SetBackground(.12,.12,.12)
        self.widget.GetRenderWindow().AddRenderer(self.renderer)
        self.widget.GetRenderWindow().GetInteractor().SetInteractorStyle(vtk.vtkInteractorStyleTrackballCamera())
        mapper=vtk.vtkPolyDataMapper();mapper.SetInputData(poly)
        mapper.SetScalarModeToUseCellFieldData();mapper.SelectColorArray("heat_rgb")
        mapper.SetColorModeToDirectScalars()
        actor=vtk.vtkActor();actor.SetMapper(mapper)
        actor.GetProperty().LightingOff()
        self.actor = actor
        self.picker = vtk.vtkCellPicker()
        self.picker.SetTolerance(0.005)
        self.picker.PickFromListOn()
        self.picker.AddPickList(actor)
        self._mouse_down = False
        self._observers_added = False
        self.renderer.AddActor(actor)
        self.lut=vtk.vtkLookupTable();self.lut.SetNumberOfTableValues(256)
        self.bar=vtk.vtkScalarBarActor();self.bar.SetLookupTable(self.lut);self.bar.SetTitle("Thickness (mm)")
        self.bar.SetNumberOfLabels(5);self.bar.SetWidth(.12);self.bar.SetHeight(.65)
        self.renderer.AddViewProp(self.bar)
        axes=vtk.vtkAxesActor();axes.SetXAxisLabelText("R");axes.SetYAxisLabelText("A");axes.SetZAxisLabelText("S")
        self.orientation=vtk.vtkOrientationMarkerWidget()
        self.orientation.SetOrientationMarker(axes)
        self.orientation.SetInteractor(self.widget.GetRenderWindow().GetInteractor())
        self.orientation.SetViewport(0,0,.22,.22)
        self.initialized=False
        self.maximum.valueChanged.connect(manager.set_maximum)
        reset.clicked.connect(self.reset_view)
        self.update_colors(manager.maximum, render=False)
        self.reset_view(render=False)
        self._shortcuts = []
        for seq, fn in (
            ("1", lambda: manager.set_mode("thickness")),
            ("2", lambda: manager.set_mode("roi20")),
            ("3", lambda: manager.set_mode("fcl")),
            ("R", self.reset_view),
            ("Ctrl+F", self.reset_view),
            ("Ctrl+S", self.save_screenshot),
            (Qt.Key_Left, lambda: self._nudge_camera("left")),
            (Qt.Key_Right, lambda: self._nudge_camera("right")),
            (Qt.Key_Up, lambda: self._nudge_camera("up")),
            (Qt.Key_Down, lambda: self._nudge_camera("down")),
        ):
            sc = QtWidgets.QShortcut(QKeySequence(seq), self)
            sc.setContext(Qt.WindowShortcut)
            sc.activated.connect(fn)
            self._shortcuts.append(sc)

    def _nudge_camera(self, direction):
        nudge_3d_camera(self.renderer, direction, step_deg=10.0)
        if self.initialized and self.isVisible() and not self._disposed:
            self.widget.GetRenderWindow().Render()

    def update_colors(self, maximum, render=True):
        mode = self.manager.mode
        bone_cn = "股骨" if self.name == "femur" else "胫骨"
        self.maximum.blockSignals(True)
        self.maximum.setValue(maximum)
        self.maximum.blockSignals(False)
        for mk, btn in self.mode_buttons.items():
            btn.blockSignals(True)
            btn.setChecked(mk == mode)
            btn.blockSignals(False)

        if mode == "roi20":
            self.maximum.setEnabled(False)
            self.scale_label.setText("20 亚区分类色")
            self.bar.SetVisibility(False)
            self.setWindowTitle(f"{bone_cn} 20 亚区划分")
            self.note.setText("20 亚区解剖分区图（颜色仅用于区分软骨亚区，不代表病变严重程度）　灰：非评估骨面")
            self.roi_panel.setVisible(True)
            colors = colors_for_roi20(self.arrays)
        elif mode == "fcl":
            self.maximum.setEnabled(False)
            self.scale_label.setText("固定色标上限 (%)")
            self.bar.SetVisibility(True)
            self.bar.SetTitle("FCL (%)")
            self.setWindowTitle(f"{bone_cn} 分区 FCL")
            self.note.setText("分区全层缺损严重度：绿 (0%) → 黄 (20%) → 橙 (50%) → 红 (100%)　灰：未评估　紫：无效")
            self.roi_panel.setVisible(True)
            colors = colors_for_fcl(self.arrays)
            self.lut.SetTableRange(0, 100)
            self.lut.Build()
            for i in range(256):
                color = fcl_severity_rgb(i / 255.0) / 255.0
                self.lut.SetTableValue(i, *color, 1)
        else:
            self.maximum.setEnabled(True)
            self.scale_label.setText("统一色标上限 (mm)")
            self.bar.SetVisibility(True)
            self.bar.SetTitle("Thickness (mm)")
            self.setWindowTitle(f"{bone_cn} 软骨厚度")
            self.note.setText(self.thickness_note)
            self.roi_panel.setVisible(False)
            colors = colors_for(self.arrays, maximum)
            self.lut.SetTableRange(0, maximum)
            self.lut.Build()
            for i in range(256):
                color = thickness_palette_rgb(i / 255.0) / 255.0
                self.lut.SetTableValue(i, *color, 1)

        rgb=numpy_to_vtk(colors,deep=True);rgb.SetName("heat_rgb")
        self.poly.GetCellData().RemoveArray("heat_rgb");self.poly.GetCellData().AddArray(rgb);self.poly.Modified()
        if render and self.initialized and self.isVisible() and not self._disposed:self.widget.GetRenderWindow().Render()

    def reset_view(self, checked=False, render=True):
        target=self.manager.centers[self.name]
        other=self.manager.centers["tibia" if self.name=="femur" else "femur"]
        direction=other-target
        if np.linalg.norm(direction)<1e-6: direction=np.array([0,0,-1 if self.name=="femur" else 1.])
        direction=direction/np.linalg.norm(direction)
        up=np.array([0.,1.,0.]);up-=np.dot(up,direction)*direction
        if np.linalg.norm(up)<1e-6: up=np.array([1.,0.,0.])
        camera=self.renderer.GetActiveCamera()
        camera.SetFocalPoint(*target);camera.SetPosition(*(target+direction*300));camera.SetViewUp(*up)
        camera.ParallelProjectionOn()
        self.renderer.ResetCamera();self.renderer.ResetCameraClippingRange()
        if render and self.initialized and self.isVisible() and not self._disposed:self.widget.GetRenderWindow().Render()

    def closeEvent(self, event):
        # Closing a viewer is not disposal: retain VTK context and camera.
        event.ignore()
        self.hide()

    def reject(self):
        # Escape follows the same hide-only path.
        self.hide()

    def showEvent(self,event):
        super().showEvent(event)
        QTimer.singleShot(0, self._render_after_show)

    def _on_pick_event(self, _obj, _event, is_click=False):
        if self._disposed or not self.initialized:
            return
        if not is_click and self._mouse_down:
            return
        interactor = self.widget.GetRenderWindow().GetInteractor()
        x, y = interactor.GetEventPosition()
        self.picker.Pick(x, y, 0, self.renderer)
        cid = self.picker.GetCellId()
        self.pick_label.setText(format_pick_readout(cid, self.arrays, self.manager.regional_fcl))

    def _on_left_press(self, obj, event):
        self._mouse_down = True
        self._on_pick_event(obj, event, is_click=True)

    def _on_left_release(self, _obj, _event):
        self._mouse_down = False

    def save_screenshot(self):
        if self._disposed or not self.initialized:
            return
        mode_tag = self.manager.mode if self.manager.mode in ("thickness", "roi20", "fcl") else "thickness"
        default_name = f"{self.name}_{mode_tag}.png"
        save_path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "保存 3D 视图截图", default_name, "PNG (*.png)")
        if not save_path:
            return
        try:
            self.widget.GetRenderWindow().Render()
            w2i = vtk.vtkWindowToImageFilter()
            w2i.SetInput(self.widget.GetRenderWindow())
            w2i.ReadFrontBufferOff()
            w2i.Update()
            writer = vtk.vtkPNGWriter()
            writer.SetFileName(save_path)
            writer.SetInputConnection(w2i.GetOutputPort())
            writer.Write()
            QtWidgets.QMessageBox.information(self, "截图已保存", f"已保存至：\n{save_path}")
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "截图失败", str(exc))

    def _render_after_show(self):
        if self._disposed or not self.isVisible():
            return
        if not self.initialized:
            self.widget.Initialize()
            self.orientation.SetEnabled(1)
            self.orientation.InteractiveOff()
            if not self._observers_added:
                interactor = self.widget.GetRenderWindow().GetInteractor()
                interactor.AddObserver("MouseMoveEvent", lambda o, e: self._on_pick_event(o, e, is_click=False))
                interactor.AddObserver("LeftButtonPressEvent", self._on_left_press)
                interactor.AddObserver("LeftButtonReleaseEvent", self._on_left_release)
                self._observers_added = True
            self.initialized=True
        self.widget.GetRenderWindow().Render()

    def dispose(self):
        if self._disposed:
            return
        self._disposed = True
        self.hide()
        if self.initialized:
            self.orientation.SetEnabled(0)
        self.orientation.SetInteractor(None)
        self.widget.Finalize()
        self.initialized = False
        self.deleteLater()

class ThicknessViews:
    def __init__(self,parent):
        self.parent=parent;self.windows={};self.maximum=5.;self.centers={}
        self.mode="thickness";self.fcl_available=False;self.regional_fcl={}
    def clear(self):
        for window in self.windows.values():window.dispose()
        self.windows={}
    def load(self,files):
        meta=json.loads(Path(files["thickness_manifest"]).read_text(encoding="utf-8-sig"))
        if meta.get("coordinate_system")!="NIfTI RAS" or meta.get("units")!="mm" or meta.get("association")!="CellData":
            raise ValueError("厚度模型坐标或属性约定不兼容")
        meshes={name:read_mesh(files[name+"_thickness"],label) for name,label in (("femur",1),("tibia",3))}
        self.clear()
        self.fcl_available=all("roi_id" in arrays and "fcl_percent" in arrays for _,arrays in meshes.values())
        self.mode="roi20" if self.fcl_available else "thickness"
        self.regional_fcl=meta.get("regional_fcl",{})
        for name,(poly,arrays) in meshes.items():
            value=meta.get("bones",{}).get(name,{}).get("assessed_center_ras_mm")
            center=np.asarray(value,dtype=float) if value is not None else np.asarray(poly.GetCenter())
            if center.shape!=(3,) or not np.isfinite(center).all():center=np.asarray(poly.GetCenter())
            self.centers[name]=center
        # Fixed 5 mm default supports comparisons; both views can change it together.
        try:
            for name,(poly,arrays) in meshes.items():
                self.windows[name]=ThicknessWindow(name,poly,arrays,self,self.parent)
        except Exception:
            self.clear();raise
    def set_mode(self,mode):
        if mode in ("roi20", "fcl") and not self.fcl_available: return
        if mode not in ("thickness", "roi20", "fcl"): return
        self.mode=mode
        val = 100. if mode == "fcl" else self.maximum
        for window in self.windows.values():
            window.update_colors(val)

    def set_maximum(self,value):
        if self.mode != "thickness": return
        self.maximum=max(.1,float(value))
        for window in self.windows.values():window.update_colors(self.maximum)
    def show(self):
        if not self.windows:
            return
        screen=self.parent.screen().availableGeometry()
        width=min(650,screen.width()//2)
        height=min(650,screen.height())
        for i,window in enumerate(self.windows.values()):
            # Position hidden windows before showing, avoiding immediate
            # resize/recreation of a just-rendered native OpenGL window.
            if not window.isVisible():
                window.resize(width,height)
                window.move(screen.left()+i*width,screen.top())
            window.showNormal()
            window.raise_()
            window.activateWindow()
