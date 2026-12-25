import json
import math
from PyQt5 import QtWidgets
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor


def _fmt_num(val, digits=4, suffix=""):
    if val is None:
        return "—"
    try:
        x = float(val)
    except (TypeError, ValueError):
        return str(val)
    if not math.isfinite(x):
        return "—"
    return f"{x:.{digits}f}{suffix}"


class QcDialog(QtWidgets.QDialog):
    """Structured bone-driven registration QC viewer with raw JSON toggle."""

    def __init__(self, qc, parent=None):
        super().__init__(parent)
        self.setWindowTitle("配准质控报告 (Registration QC)")
        self.resize(700, 460)
        qc = qc if isinstance(qc, dict) else {}

        layout = QtWidgets.QVBoxLayout(self)

        femur_dice = qc.get("femur_dice")
        tibia_dice = qc.get("tibia_dice")
        if "operational_qc_pass" in qc:
            passed = bool(qc["operational_qc_pass"])
        else:
            passed = (
                femur_dice is not None and float(femur_dice) >= 0.90
                and tibia_dice is not None and float(tibia_dice) >= 0.90
            )

        banner = QtWidgets.QLabel(
            "配准质控通过 (QC PASS) — 骨骼驱动对齐满足下游 20 亚区定量要求"
            if passed
            else "配准需人工复核 (QC WARNING) — 存在低于运行阈值的骨骼对齐指标"
        )
        banner.setAlignment(Qt.AlignCenter)
        banner.setStyleSheet(
            f"background: {'#0f766e' if passed else '#9f1239'}; "
            "color: #ffffff; font-weight: bold; padding: 10px; border-radius: 6px;"
        )
        layout.addWidget(banner)

        rows = [
            ("股骨 Femur Dice", "femur_dice", "≥ 0.90", "0.981 ± 0.003", lambda v: v >= 0.90, 4, ""),
            ("胫骨 Tibia Dice", "tibia_dice", "≥ 0.90", "0.975 ± 0.005", lambda v: v >= 0.90, 4, ""),
            ("骨骼联合 Dice", "bone_union_dice", "参考", "0.978 ± 0.004", None, 4, ""),
            ("股骨 ASSD", "femur_assd_mm", "参考", "≤ 0.50 mm", None, 3, " mm"),
            ("胫骨 ASSD", "tibia_assd_mm", "参考", "≤ 0.50 mm", None, 3, " mm"),
            ("骨骼联合 ASSD", "bone_union_assd_mm", "参考", "0.337 ± 0.054 mm", None, 3, " mm"),
            ("股骨 HD95", "femur_hd95_mm", "≤ 5.0 mm", "0.8–1.1 mm", lambda v: v <= 5.0, 3, " mm"),
            ("胫骨 HD95", "tibia_hd95_mm", "≤ 5.0 mm", "0.9–1.2 mm", lambda v: v <= 5.0, 3, " mm"),
            ("骨骼联合 HD95", "bone_union_hd95_mm", "参考", "0.987 ± 0.207 mm", None, 3, " mm"),
        ]

        table = QtWidgets.QTableWidget(len(rows), 5)
        table.setAlternatingRowColors(True)
        table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        table.setHorizontalHeaderLabels(["质控指标", "当前测量值", "通过阈值", "103 例基准参考", "状态"])
        table.setStyleSheet("""
            QTableWidget {
                background-color: #292c31;
                alternate-background-color: #34383e;
                color: #e8eaed;
                gridline-color: #41464e;
            }
        """)

        for r, (label, key, thresh, ref, checker, digits, suffix) in enumerate(rows):
            val = qc.get(key)
            table.setItem(r, 0, QtWidgets.QTableWidgetItem(label))
            table.setItem(r, 1, QtWidgets.QTableWidgetItem(_fmt_num(val, digits, suffix)))
            table.setItem(r, 2, QtWidgets.QTableWidgetItem(thresh))
            table.setItem(r, 3, QtWidgets.QTableWidgetItem(ref))
            if checker is None or val is None:
                status_item = QtWidgets.QTableWidgetItem("参考")
                status_item.setForeground(QColor("#a6adb7"))
            else:
                try:
                    ok = bool(checker(float(val)))
                except (TypeError, ValueError):
                    ok = False
                status_item = QtWidgets.QTableWidgetItem("通过" if ok else "超阈值")
                status_item.setForeground(QColor("#2dbe50" if ok else "#f87171"))
            status_item.setTextAlignment(Qt.AlignCenter)
            table.setItem(r, 4, status_item)

        table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        layout.addWidget(table, 1)

        meta_text = (
            f"配准模型：{qc.get('model', 'unigradicon')}   |   "
            f"骨骼膨胀 ROI：{qc.get('bone_dilation_mm', '—')} mm   |   "
            f"IO 迭代：{qc.get('io_iterations', 'None')}"
        )
        meta_label = QtWidgets.QLabel(meta_text)
        meta_label.setStyleSheet("color: #a6adb7;")
        layout.addWidget(meta_label)

        self.raw_json = QtWidgets.QPlainTextEdit()
        self.raw_json.setReadOnly(True)
        self.raw_json.setPlainText(json.dumps(qc, ensure_ascii=False, indent=2))
        self.raw_json.setMaximumHeight(160)
        self.raw_json.hide()
        layout.addWidget(self.raw_json)

        btns = QtWidgets.QHBoxLayout()
        toggle_btn = QtWidgets.QPushButton("显示原始 JSON")
        toggle_btn.setCheckable(True)
        toggle_btn.toggled.connect(lambda checked: (
            self.raw_json.setVisible(checked),
            toggle_btn.setText("隐藏原始 JSON" if checked else "显示原始 JSON"),
        ))
        btns.addWidget(toggle_btn)
        btns.addStretch()
        close_btn = QtWidgets.QPushButton("关闭")
        close_btn.clicked.connect(self.accept)
        btns.addWidget(close_btn)
        layout.addLayout(btns)
