from pathlib import Path

from PyQt5 import QtWidgets
from PyQt5.QtCore import Qt, QSize, QPointF
from PyQt5.QtGui import QIcon, QPixmap, QPainter, QPen, QColor, QPolygonF

BUTTON_STYLE = """
QToolButton {
    background: #34383e;
    border: 1px solid #41464e;
    border-radius: 5px;
    padding: 4px 10px;
    color: #e8eaed;
    font-size: 9.5pt;
}
QToolButton:hover { background: #3e4249; border-color: #f59e42; }
QToolButton:pressed { background: #4a4034; }
QToolButton:disabled { color: #858b94; background: #292c31; border-color: #363a40; }
QToolButton::menu-indicator {
    subcontrol-origin: padding;
    subcontrol-position: center right;
    right: 6px;
}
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
    toolbar.setStyleSheet("QToolBar {background:#292c31;border:0;spacing:6px;padding:4px 8px;}")
    window.addToolBar(toolbar)

    # Compact BoneAnchor brand mark on the left of the toolbar
    brand = QtWidgets.QWidget(toolbar)
    brand_lay = QtWidgets.QHBoxLayout(brand)
    brand_lay.setContentsMargins(2, 0, 8, 0)
    brand_lay.setSpacing(6)
    icon_file = Path(__file__).resolve().parents[1] / "assets" / "app_icon.png"
    if icon_file.is_file():
        logo_lbl = QtWidgets.QLabel(brand)
        pix = QPixmap(str(icon_file))
        if not pix.isNull():
            logo_lbl.setPixmap(pix.scaled(28, 28, Qt.KeepAspectRatio, Qt.SmoothTransformation))
            brand_lay.addWidget(logo_lbl)
    name_lbl = QtWidgets.QLabel("BoneAnchor", brand)
    name_lbl.setStyleSheet("color: #f59e42; font-size: 11.5pt; font-weight: bold;")
    brand_lay.addWidget(name_lbl)
    toolbar.addWidget(brand)
    toolbar.addSeparator()

    menu=window.menuBar().addMenu("功能")
    more=QtWidgets.QMenu("更多",toolbar)
    actions={}
    window.toolbar_buttons={}
    by_key={item[0]:item for item in entries}
    primary=("open","analysis","metrics","thickness","display")
    for key,title,callback,icon,tip in entries:
        action=QtWidgets.QAction(toolbar_icon(key) if key in primary else window.style().standardIcon(icon),title,window)
        action.setToolTip(tip)
        action.triggered.connect(callback)
        actions[key]=action
        menu.addAction(action)
        if key not in primary:
            more.addAction(action)
    for key in primary:
        button=QtWidgets.QToolButton(toolbar)
        button.setDefaultAction(actions[key])
        button.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        button.setIconSize(QSize(18,18))
        button.setMinimumHeight(34)
        button.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Fixed)
        button.setStyleSheet(BUTTON_STYLE + (
            "QToolButton:enabled {background:#f59e42;color:#202226;border-color:#f59e42;font-weight:bold;} QToolButton:hover:enabled {background:#ffb65f;}" if key=="analysis" else ""))
        toolbar.addWidget(button)
        window.toolbar_buttons[key]=button
    button=QtWidgets.QToolButton(toolbar)
    button.setText("更多")
    button.setIcon(toolbar_icon("more"))
    button.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
    button.setPopupMode(QtWidgets.QToolButton.InstantPopup)
    button.setMenu(more)
    button.setMinimumHeight(34)
    button.setIconSize(QSize(18,18))
    button.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Fixed)
    button.setStyleSheet(BUTTON_STYLE + "QToolButton { padding-right: 22px; }")
    toolbar.addWidget(button)
    return actions

class AnalysisDialog(QtWidgets.QDialog):
    SEG_MODE_ITEMS = (
        ("2D + 3D 集成（推荐，高精度）", "ensemble"),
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
        self.setMinimumWidth(480)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(QtWidgets.QLabel("一键运行全流程，或选择其中一个步骤"))

        mode_row = QtWidgets.QHBoxLayout()
        mode_row.addWidget(QtWidgets.QLabel("分割模型模式："))
        self.seg_mode_combo = QtWidgets.QComboBox(self)
        allowed_modes = list(available_seg_modes) if available_seg_modes else None
        selected_idx = 0
        for idx, (label, mode_key) in enumerate(self.SEG_MODE_ITEMS):
            self.seg_mode_combo.addItem(label, mode_key)
            if allowed_modes is not None:
                is_ok = mode_key in allowed_modes
                item = self.seg_mode_combo.model().item(idx)
                if item is not None:
                    item.setEnabled(is_ok)
            if mode_key == self.seg_mode:
                selected_idx = idx
        if allowed_modes and self.seg_mode_combo.itemData(selected_idx) not in allowed_modes:
            for idx in range(self.seg_mode_combo.count()):
                if self.seg_mode_combo.itemData(idx) in allowed_modes:
                    selected_idx = idx
                    break
        self.seg_mode_combo.setCurrentIndex(selected_idx)
        self.seg_mode_combo.setToolTip("2D+3D 概率集成在 103 例独立测试集上取得最优分割与形态学精度")
        mode_row.addWidget(self.seg_mode_combo, 1)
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
        self.seg_mode = self.seg_mode_combo.currentData() or self.seg_mode
        self.operation = operation
        self.accept()

