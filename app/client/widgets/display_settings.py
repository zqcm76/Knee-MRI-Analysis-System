from PyQt5 import QtWidgets
from PyQt5.QtCore import Qt, pyqtSignal

if __package__:
    from ..case_loader import ROIS, roi20_palette, roi_zh
else:
    from case_loader import ROIS, roi20_palette, roi_zh

_SIDEBAR_BTN_STYLE = """
QPushButton {
    background: #34383e;
    color: #e8eaed;
    border: 1px solid #41464e;
    border-radius: 4px;
    padding: 4px 6px;
    font-size: 8.5pt;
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


class DisplaySettingsWidget(QtWidgets.QFrame):
    """Embedded, directly visible right-hand sidebar panel (no popup/dropdown)."""

    surface_changed = pyqtSignal()
    surface_mode_changed = pyqtSignal(str)
    bone_contour_changed = pyqtSignal()
    crosshair_changed = pyqtSignal()
    template_changed = pyqtSignal()
    patient_changed = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("DisplaySidebar")
        self.setStyleSheet(
            "QFrame#DisplaySidebar { background: #26292e; border: 1px solid #3a3f47; border-radius: 4px; }"
            "QGroupBox { font-size: 8.5pt; margin-top: 10px; padding-top: 8px; }"
            "QLabel, QCheckBox { font-size: 8.5pt; }"
        )
        self.setFixedWidth(288)
        self._surface_mode = "segmentation"

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QtWidgets.QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        outer.addWidget(scroll)

        body = QtWidgets.QWidget()
        self._body_layout = QtWidgets.QVBoxLayout(body)
        self._body_layout.setContentsMargins(8, 6, 8, 8)
        self._body_layout.setSpacing(6)
        scroll.setWidget(body)

        # Group 1: 3D display mode
        self._mode_group_box = QtWidgets.QGroupBox("三维显示模式")
        mode_lay = QtWidgets.QVBoxLayout(self._mode_group_box)
        mode_lay.setContentsMargins(6, 6, 6, 6)
        mode_lay.setSpacing(5)

        btn_row = QtWidgets.QHBoxLayout()
        btn_row.setSpacing(4)
        self.mode_btn_group = QtWidgets.QButtonGroup(self)
        self.mode_btn_group.setExclusive(True)
        self.mode_buttons = {}
        for mk, title in (
            ("roi20", "20 亚区"),
            ("coverage", "软骨覆盖"),
            ("segmentation", "分割模型"),
        ):
            btn = QtWidgets.QPushButton(title, self)
            btn.setCheckable(True)
            btn.setStyleSheet(_SIDEBAR_BTN_STYLE)
            btn.clicked.connect(lambda checked=False, m=mk: self._on_mode_clicked(m))
            self.mode_btn_group.addButton(btn)
            btn_row.addWidget(btn)
            self.mode_buttons[mk] = btn
        self.mode_buttons["segmentation"].setChecked(True)
        mode_lay.addLayout(btn_row)

        # Compatibility checkbox kept synced with mode="coverage"
        self.coverage_check = QtWidgets.QCheckBox("显示软骨覆盖区域")
        self.coverage_check.setChecked(True)
        self.coverage_check.hide()

        self.legend = QtWidgets.QLabel(
            '<span style="color:#2dbe50">■ 软骨覆盖</span>　<span style="color:#9ca3af">■ 其余骨面</span>'
        )
        self.legend.setTextFormat(Qt.RichText)
        self.legend.hide()
        mode_lay.addWidget(self.legend)

        # 20-subregion Chinese color legend (2 cols x 10 rows)
        self.roi20_legend = QtWidgets.QFrame(self)
        self.roi20_legend.setStyleSheet("background: #202226; border: 1px solid #363a40; border-radius: 3px;")
        rg = QtWidgets.QGridLayout(self.roi20_legend)
        rg.setContentsMargins(6, 5, 6, 5)
        rg.setHorizontalSpacing(6)
        rg.setVerticalSpacing(2)
        palette = roi20_palette()
        for idx, code in enumerate(ROIS):
            rid = idx + 1
            r, g, b = (int(palette[rid][0]), int(palette[rid][1]), int(palette[rid][2]))
            lbl = QtWidgets.QLabel(f'<span style="color:rgb({r},{g},{b})">■</span> {roi_zh(code)}')
            lbl.setTextFormat(Qt.RichText)
            lbl.setStyleSheet("border: none; font-size: 7.8pt; color: #d8dce2;")
            rg.addWidget(lbl, idx % 10, idx // 10)
        self.roi20_legend.hide()
        mode_lay.addWidget(self.roi20_legend)

        self._mode_extra_layout = mode_lay
        self._body_layout.addWidget(self._mode_group_box)

        # Group 2: 2D Slice Overlays
        overlay_box = QtWidgets.QGroupBox("二维切片叠加")
        ov_lay = QtWidgets.QVBoxLayout(overlay_box)
        ov_lay.setContentsMargins(6, 6, 6, 6)
        ov_lay.setSpacing(4)

        self.crosshair_check = QtWidgets.QCheckBox("三视图十字线显示 [X]（居中: C）")
        self.crosshair_check.setChecked(True)
        self.crosshair_check.setToolTip("左键定位 · 中键平移 · 右键调窗 · Ctrl+右键/滚轮缩放 · Ctrl+左键点击 3D 同步")
        self.crosshair_check.toggled.connect(self.crosshair_changed.emit)
        ov_lay.addWidget(self.crosshair_check)

        def _slider_row(label_text, default_val, slot):
            r = QtWidgets.QHBoxLayout()
            r.setSpacing(4)
            r.addWidget(QtWidgets.QLabel(label_text))
            s = QtWidgets.QSlider(Qt.Horizontal)
            s.setRange(0, 100)
            s.setValue(default_val)
            s.valueChanged.connect(slot)
            t = QtWidgets.QLabel(f"{default_val}%")
            t.setFixedWidth(34)
            t.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            r.addWidget(s, 1)
            r.addWidget(t)
            return r, s, t

        self.patient_check = QtWidgets.QCheckBox("患者软骨分割 [S]（不透明度: A/D）")
        self.patient_check.setChecked(True)
        self.patient_check.toggled.connect(self.patient_changed.emit)
        ov_lay.addWidget(self.patient_check)
        p_row, self.patient_opacity, self.patient_opacity_text = _slider_row("不透明度", 40, self.patient_changed.emit)
        ov_lay.addLayout(p_row)
        ov_lay.addWidget(QtWidgets.QLabel(
            '<span style="color:#26e659">■ 股骨软骨</span> '
            '<span style="color:#f2d933">■ 内侧胫骨</span> '
            '<span style="color:#f28c26">■ 外侧胫骨</span>'
        ))

        self.template_check = QtWidgets.QCheckBox("模板软骨参考 [W]（不透明度: Q/E）")
        self.template_check.setChecked(True)
        self.template_check.toggled.connect(self.template_changed.emit)
        ov_lay.addWidget(self.template_check)
        t_row, self.template_opacity, self.template_opacity_text = _slider_row("不透明度", 40, self.template_changed.emit)
        ov_lay.addLayout(t_row)
        ov_lay.addWidget(QtWidgets.QLabel('<span style="color:#cc40ff">■ 模板软骨参考</span>（非厚度差值）'))

        self.bone_contour_check = QtWidgets.QCheckBox("骨骼配准轮廓 [B]")
        self.bone_contour_check.setChecked(False)
        self.bone_contour_check.setToolTip("直观检查纯骨骼配准精度")
        self.bone_contour_check.toggled.connect(self.bone_contour_changed.emit)
        ov_lay.addWidget(self.bone_contour_check)
        ov_lay.addWidget(QtWidgets.QLabel(
            '<span style="color:#f5a623">■ 患者骨骼</span>　<span style="color:#00d9ff">■ 模板骨骼</span>'
        ))
        self._body_layout.addWidget(overlay_box)

        # Group 3: 3D Parts & Opacity
        self._parts_group_box = QtWidgets.QGroupBox("三维部件与透明度")
        parts_lay = QtWidgets.QVBoxLayout(self._parts_group_box)
        parts_lay.setContentsMargins(6, 6, 6, 6)
        parts_lay.setSpacing(4)

        self.template_3d_check = QtWidgets.QCheckBox("3D 模板软骨参考")
        self.template_3d_check.setChecked(True)
        self.template_3d_check.toggled.connect(self.surface_changed.emit)
        parts_lay.addWidget(self.template_3d_check)
        t3_row, self.template_3d_opacity, self.template_3d_opacity_text = _slider_row(
            "不透明度", 35, self.surface_changed.emit
        )
        parts_lay.addLayout(t3_row)
        self._parts_extra_layout = parts_lay
        self._body_layout.addWidget(self._parts_group_box)
        self._body_layout.addStretch(1)

    def _on_mode_clicked(self, mode):
        self.set_surface_mode(mode, emit_signal=True)

    def surface_mode(self):
        return self._surface_mode

    def set_surface_mode(self, mode, emit_signal=False):
        if mode not in self.mode_buttons:
            return
        self._surface_mode = mode
        for mk, btn in self.mode_buttons.items():
            btn.blockSignals(True)
            btn.setChecked(mk == mode)
            btn.blockSignals(False)
        self.coverage_check.blockSignals(True)
        self.coverage_check.setChecked(mode == "coverage")
        self.coverage_check.blockSignals(False)
        self.roi20_legend.setVisible(mode == "roi20" and self.mode_buttons["roi20"].isEnabled())
        self.legend.setVisible(mode == "coverage" and self.mode_buttons["coverage"].isEnabled())
        if emit_signal:
            self.surface_mode_changed.emit(mode)
            self.surface_changed.emit()

    def set_mode_availability(self, has_roi20, has_coverage):
        self.mode_buttons["roi20"].setEnabled(bool(has_roi20))
        self.mode_buttons["coverage"].setEnabled(bool(has_coverage))
        self.mode_buttons["roi20"].setToolTip("查看 20 亚区三维分类划分 [1]（无红渐变）" if has_roi20 else "完成形态学计算后可用")
        self.mode_buttons["coverage"].setToolTip("绿色表示软骨覆盖，灰色表示其余骨面 [2]" if has_coverage else "完成形态学计算后可用")
        self.mode_buttons["segmentation"].setToolTip("查看三维分割模型 [3]")
        self.roi20_legend.setVisible(self._surface_mode == "roi20" and bool(has_roi20))
        self.legend.setVisible(self._surface_mode == "coverage" and bool(has_coverage))

    def install_sections(self, parts, cartilage_check):
        self._mode_extra_layout.addWidget(cartilage_check)
        parts.setParent(self._parts_group_box)
        parts.setWindowFlags(Qt.Widget)
        parts.layout().setContentsMargins(0, 0, 0, 0)
        # Hide dialog-only widgets when embedded directly in the sidebar
        for i in range(parts.layout().count()):
            item = parts.layout().itemAt(i)
            w = item.widget() if item is not None else None
            if isinstance(w, QtWidgets.QLabel):
                w.hide()
        if hasattr(parts, "close_button"):
            parts.close_button.hide()
        self._parts_extra_layout.addWidget(parts)
        parts.show()
