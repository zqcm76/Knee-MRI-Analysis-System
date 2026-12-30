from pathlib import Path

from PyQt5 import QtWidgets
from PyQt5.QtCore import Qt, QSize, QPointF
from PyQt5.QtGui import QIcon, QPixmap, QPainter, QPen, QColor, QPolygonF

if __package__:
    from ..case_loader import CLINICAL_SHORTCUTS
else:
    from case_loader import CLINICAL_SHORTCUTS

BUTTON_STYLE = """
QToolButton {
    background: #34383e;
    border: 1px solid #41464e;
    border-radius: 5px;
    padding: 4px 8px;
    color: #e8eaed;
    font-size: 9pt;
}
QToolButton:hover { background: #3e4249; border-color: #f59e42; }
QToolButton:pressed { background: #4a4034; }
QToolButton:checked { background: #4a4034; border-color: #f59e42; color: #f59e42; }
QToolButton:disabled { color: #858b94; background: #292c31; border-color: #363a40; }
"""

MODE_BTN_STYLE = """
QPushButton {
    background: #34383e;
    border: 1px solid #41464e;
    border-radius: 5px;
    padding: 6px 10px;
    color: #e8eaed;
    font-size: 9pt;
}
QPushButton:hover { border-color: #f59e42; }
QPushButton:checked {
    background: #4a4034;
    border: 1px solid #f59e42;
    color: #f59e42;
    font-weight: bold;
}
QPushButton:disabled { color: #858b94; background: #292c31; border-color: #363a40; }
"""

def toolbar_icon(key):
    pix=QPixmap(32,32);pix.fill(Qt.transparent)
    p=QPainter(pix);p.setRenderHint(QPainter.Antialiasing)
    p.setPen(QPen(QColor("#202226" if key=="analysis" else "#e8eaed"),2))
    p.setBrush(Qt.NoBrush)
    if key=="open":
        p.drawRoundedRect(3,9,26,19,2,2);p.drawLine(4,9,4,5);p.drawLine(4,5,14,5);p.drawLine(14,5,18,9)
    elif key=="analysis":
        p.drawPolygon(QPolygonF([QPointF(9,5),QPointF(26,16),QPointF(9,27)]))
    elif key=="metrics":
        p.drawRoundedRect(6,3,21,26,2,2)
        for y in (10,16,22):p.drawLine(11,y,22,y)
    elif key=="thickness":
        for x,y in ((6,22),(14,12),(22,5)):p.drawRoundedRect(x,y,5,28-y,1,1)
    elif key=="display":
        for y,x in ((8,11),(16,22),(24,15)):
            p.drawLine(4,y,28,y);p.drawEllipse(x-3,y-3,6,6)
    else:
        for x in (7,16,25):p.drawEllipse(x-2,14,4,4)
    p.end()
    return QIcon(pix)

def make_toolbar(window, entries):
    toolbar=QtWidgets.QToolBar("常用功能",window)
    toolbar.setMovable(False)
    toolbar.setStyleSheet("QToolBar {background:#292c31;border:0;spacing:4px;padding:4px 6px;}")
    window.addToolBar(toolbar)
    window.menuBar().hide()

    # Compact BoneAnchor brand mark on the left of the toolbar
    brand = QtWidgets.QWidget(toolbar)
    brand_lay = QtWidgets.QHBoxLayout(brand)
    brand_lay.setContentsMargins(2, 0, 6, 0)
    brand_lay.setSpacing(6)
    icon_file = Path(__file__).resolve().parents[1] / "assets" / "app_icon.png"
    if icon_file.is_file():
        logo_lbl = QtWidgets.QLabel(brand)
        pix = QPixmap(str(icon_file))
        if not pix.isNull():
            logo_lbl.setPixmap(pix.scaled(26, 26, Qt.KeepAspectRatio, Qt.SmoothTransformation))
            brand_lay.addWidget(logo_lbl)
    name_lbl = QtWidgets.QLabel("BoneAnchor", brand)
    name_lbl.setStyleSheet("color: #f59e42; font-size: 11pt; font-weight: bold;")
    brand_lay.addWidget(name_lbl)
    toolbar.addWidget(brand)
    toolbar.addSeparator()

    actions = {}
    window.toolbar_buttons = {}
    window.toolbar_widget_actions = {}
    icon_keys = ("open", "analysis", "metrics", "thickness", "display")
    by_key = {item[0]: item for item in entries}
    ordered_keys = [
        "open", "history", "analysis", "metrics", "thickness",
        "qc", "display", "template", "reset", "shortcuts", "resume", "retry",
    ]
    ordered = [by_key[k] for k in ordered_keys if k in by_key] + [
        item for item in entries if item[0] not in ordered_keys
    ]
    for key, title, callback, icon, tip in ordered:
        action = QtWidgets.QAction(
            toolbar_icon(key) if key in icon_keys else window.style().standardIcon(icon),
            title,
            window,
        )
        action.setToolTip(tip)
        if key == "display":
            action.setCheckable(True)
            action.setChecked(True)
        action.triggered.connect(callback)
        actions[key] = action

        button = QtWidgets.QToolButton(toolbar)
        button.setDefaultAction(action)
        button.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        button.setIconSize(QSize(16, 16))
        button.setMinimumHeight(32)
        button.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Fixed)
        extra = (
            "QToolButton:enabled {background:#f59e42;color:#202226;border-color:#f59e42;font-weight:bold;} "
            "QToolButton:hover:enabled {background:#ffb65f;}"
            if key == "analysis" else ""
        )
        button.setStyleSheet(BUTTON_STYLE + extra)
        widget_action = toolbar.addWidget(button)
        window.toolbar_buttons[key] = button
        window.toolbar_widget_actions[key] = widget_action
        if key in ("resume", "retry"):
            widget_action.setVisible(False)
    return actions

class AnalysisDialog(QtWidgets.QDialog):
    SEG_MODE_ITEMS = (
        ("2D + 3D 集成（推荐）", "ensemble"),
        ("2D U-Net（快速）", "2d"),
        ("3D Full-Res", "3d_fullres"),
    )

    def __init__(
        self,
        enabled,
        side,
        parent=None,
        available_templates=None,
        available_seg_modes=None,
        default_seg_mode=None,
    ):
        super().__init__(parent)
        self.operation = None
        self.seg_mode = default_seg_mode or "ensemble"
        self.setWindowTitle("选择分析任务")
        self.setMinimumWidth(520)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(QtWidgets.QLabel("一键运行全流程，或选择其中一个步骤"))

        mode_row = QtWidgets.QHBoxLayout()
        mode_row.addWidget(QtWidgets.QLabel("分割模型："))
        self.seg_mode_group = QtWidgets.QButtonGroup(self)
        self.seg_mode_group.setExclusive(True)
        self.seg_mode_buttons = {}
        allowed_modes = list(available_seg_modes) if available_seg_modes else None
        for label, mode_key in self.SEG_MODE_ITEMS:
            btn = QtWidgets.QPushButton(label, self)
            btn.setCheckable(True)
            btn.setStyleSheet(MODE_BTN_STYLE)
            is_ok = (allowed_modes is None) or (mode_key in allowed_modes)
            btn.setEnabled(is_ok)
            btn.setToolTip("2D+3D 概率集成在 103 例独立测试集上取得最优分割与形态学精度" if mode_key == "ensemble" else label)
            self.seg_mode_group.addButton(btn)
            self.seg_mode_buttons[mode_key] = btn
            mode_row.addWidget(btn)
        chosen_key = self.seg_mode
        if chosen_key not in self.seg_mode_buttons or not self.seg_mode_buttons[chosen_key].isEnabled():
            for mk, btn in self.seg_mode_buttons.items():
                if btn.isEnabled():
                    chosen_key = mk
                    break
        if chosen_key in self.seg_mode_buttons:
            self.seg_mode_buttons[chosen_key].setChecked(True)
            self.seg_mode = chosen_key
        mode_row.addStretch()
        layout.addLayout(mode_row)

        grid = QtWidgets.QGridLayout()
        layout.addLayout(grid)
        style = QtWidgets.QStyle
        items = [
            ("analysis", "一键分析", "分割 → 配准 → 指标计算", style.SP_MediaPlay),
            ("segmentation", "分割", "运行 nnU-Net 分割", style.SP_FileDialogDetailedView),
            ("registration", "配准", "将模板配准到当前病例", style.SP_BrowserReload),
            ("morphometry", "计算指标", "计算形态学指标及热力图", style.SP_ComputerIcon),
        ]
        self.buttons = {}
        for i, (key, title, detail, icon) in enumerate(items):
            button = QtWidgets.QToolButton(self)
            button.setText(title)
            button.setIcon(self.style().standardIcon(icon))
            button.setIconSize(QSize(32, 32))
            button.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
            button.setMinimumSize(200, 92)
            button.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
            button.setStyleSheet(BUTTON_STYLE)
            available = enabled.get(key, False)
            button.setEnabled(available)
            button.setToolTip(detail if available else "请先完成前置步骤，或等待当前任务结束")
            button.clicked.connect(lambda checked=False, operation=key: self.choose(operation))
            grid.addWidget(button, i // 2, (i % 2) * 2, 1, 2)
            self.buttons[key] = button
        note = QtWidgets.QLabel("单步执行顺序：分割 → 配准 → 计算指标。一键分析会跳过已完成步骤，继续完成剩余任务。")
        note.setWordWrap(True)
        layout.addWidget(note)

        templates = list(available_templates) if available_templates is not None else ["right"]
        if side not in templates:
            side_cn = "右膝" if side == "right" else "左膝"
            avail_cn = "、".join("右膝" if t == "right" else "左膝" for t in templates) or "无"
            warning = QtWidgets.QLabel(
                f"当前为{side_cn}：服务器当前仅配置了【{avail_cn}】健康模板，配准及一键分析需要对应模板。"
            )
            warning.setWordWrap(True)
            layout.addWidget(warning)
        close = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Cancel)
        close.button(QtWidgets.QDialogButtonBox.Cancel).setText("取消")
        close.rejected.connect(self.reject)
        layout.addWidget(close)

    def choose(self, operation):
        for mk, btn in self.seg_mode_buttons.items():
            if btn.isChecked():
                self.seg_mode = mk
                break
        self.operation = operation
        self.accept()


class ShortcutsDialog(QtWidgets.QDialog):
    """Reference guide for ITK-SNAP / Mimics-aligned mouse and keyboard shortcuts."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("鼠标与键盘快捷键指南（兼容 ITK-SNAP / Mimics 习惯）")
        self.resize(780, 560)
        layout = QtWidgets.QVBoxLayout(self)

        intro = QtWidgets.QLabel(
            "交互方式已对齐常见医学影像软件（ITK-SNAP / Materialise Mimics / PACS）。按下 F1 可随时打开本指南。"
        )
        intro.setStyleSheet("color: #a6adb7; padding-bottom: 4px;")
        layout.addWidget(intro)

        table = QtWidgets.QTableWidget(len(CLINICAL_SHORTCUTS), 3, self)
        table.setAlternatingRowColors(True)
        table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        table.verticalHeader().setVisible(False)
        table.setHorizontalHeaderLabels(["分类", "快捷键 / 鼠标操作", "功能说明"])
        for row, (cat, keys, desc) in enumerate(CLINICAL_SHORTCUTS):
            c_item = QtWidgets.QTableWidgetItem(cat)
            k_item = QtWidgets.QTableWidgetItem(keys)
            k_item.setForeground(QColor("#f59e42"))
            d_item = QtWidgets.QTableWidgetItem(desc)
            table.setItem(row, 0, c_item)
            table.setItem(row, 1, k_item)
            table.setItem(row, 2, d_item)
        hdr = table.horizontalHeader()
        hdr.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(2, QtWidgets.QHeaderView.Stretch)
        table.resizeColumnsToContents()
        for col in (0, 1):
            table.setColumnWidth(col, table.columnWidth(col) + 18)
        layout.addWidget(table, 1)

        btns = QtWidgets.QHBoxLayout()
        btns.addStretch()
        close_btn = QtWidgets.QPushButton("关闭")
        close_btn.clicked.connect(self.accept)
        btns.addWidget(close_btn)
        layout.addLayout(btns)

