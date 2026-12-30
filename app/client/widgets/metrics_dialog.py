import csv
import math
import shutil
import sys
from pathlib import Path

from PyQt5 import QtWidgets
from PyQt5.QtCore import QPointF, QRectF, Qt, QUrl
from PyQt5.QtGui import QColor, QDesktopServices, QFont, QFontMetrics, QPainter, QPen, QPolygonF

if __package__:
    from ..AnalysisWorker import ReportDownloadWorker
else:
    from AnalysisWorker import ReportDownloadWorker

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

try:
    from clinical_report import (
        COMPARTMENTS,
        COMPARTMENT_ZH_NAMES,
        HEALTHY_REFERENCE,
        ROIS,
        ROI_ZH_NAMES,
        compartment_zh,
        compute_summary_from_regions,
        roi_zh,
    )
except Exception:
    ROIS = [
        "aMFC", "ecMFC", "ccMFC", "icMFC", "pMFC",
        "aLFC", "ecLFC", "ccLFC", "icLFC", "pLFC",
        "aMTC", "eMTC", "pMTC", "iMTC", "cMTC",
        "aLTC", "eLTC", "pLTC", "iLTC", "cLTC",
    ]
    COMPARTMENTS = ["MTC", "cMFC", "LTC", "cLFC"]
    ROI_ZH_NAMES = {
        "aMFC": "内侧股骨前区",
        "ecMFC": "内侧股骨中央外缘区",
        "ccMFC": "内侧股骨中央核心区",
        "icMFC": "内侧股骨中央内缘区",
        "pMFC": "内侧股骨后区",
        "aLFC": "外侧股骨前区",
        "ecLFC": "外侧股骨中央外缘区",
        "ccLFC": "外侧股骨中央核心区",
        "icLFC": "外侧股骨中央内缘区",
        "pLFC": "外侧股骨后区",
        "aMTC": "内侧胫骨前区",
        "eMTC": "内侧胫骨外缘区",
        "pMTC": "内侧胫骨后区",
        "iMTC": "内侧胫骨内缘区",
        "cMTC": "内侧胫骨中央区",
        "aLTC": "外侧胫骨前区",
        "eLTC": "外侧胫骨外缘区",
        "pLTC": "外侧胫骨后区",
        "iLTC": "外侧胫骨内缘区",
        "cLTC": "外侧胫骨中央区",
    }
    COMPARTMENT_ZH_NAMES = {
        "MFC": "内侧股骨",
        "LFC": "外侧股骨",
        "MTC": "内侧胫骨",
        "LTC": "外侧胫骨",
        "cMFC": "内侧股骨承重区",
        "cLFC": "外侧股骨承重区",
    }

    def roi_zh(code):
        if not code:
            return "—"
        return ROI_ZH_NAMES.get(str(code), str(code))

    def compartment_zh(code):
        if not code:
            return "—"
        return COMPARTMENT_ZH_NAMES.get(str(code), str(code))

    HEALTHY_REFERENCE = {
        "compartment_mean_th_mm": {"MFC": 2.92, "LFC": 3.07, "MTC": 2.41, "LTC": 2.51},
        "spatial_biomarkers": {},
    }
    compute_summary_from_regions = None


def _fmt(val, digits=4, suffix=""):
    if val is None:
        return "不可计算"
    try:
        x = float(val)
    except (TypeError, ValueError):
        return "不可计算"
    if not math.isfinite(x):
        return "不可计算"
    return f"{x:.{digits}f}{suffix}"


class _NumericTableItem(QtWidgets.QTableWidgetItem):
    """QTableWidgetItem that sorts numerically when a numeric sort key is set."""

    def __init__(self, text, sort_value=None):
        super().__init__(text)
        self._sort_value = sort_value

    def __lt__(self, other):
        if (
            isinstance(other, _NumericTableItem)
            and self._sort_value is not None
            and other._sort_value is not None
        ):
            return self._sort_value < other._sort_value
        return super().__lt__(other)


class CompartmentRadarWidget(QtWidgets.QWidget):
    """Pure PyQt5 4-compartment thickness radar comparing current knee vs KL=0."""

    def __init__(self, current_vals, ref_vals=None, risk_level="low", parent=None):
        super().__init__(parent)
        self.keys = ("MFC", "LFC", "MTC", "LTC")
        self.labels = ("内侧股骨", "外侧股骨", "内侧胫骨", "外侧胫骨")
        self.current = [float(current_vals.get(k) or 0.0) for k in self.keys]
        ref_map = ref_vals or HEALTHY_REFERENCE["compartment_mean_th_mm"]
        self.ref = [float(ref_map.get(k) or 0.0) for k in self.keys]
        self.risk_level = risk_level
        self.max_val = max(4.0, max(self.current + self.ref, default=4.0) * 1.1)
        self.setMinimumSize(300, 265)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = float(self.width()), float(self.height())

        label_font = QFont(self.font())
        label_font.setPointSizeF(8.5)
        grid_font = QFont(self.font())
        grid_font.setPointSizeF(8.0)

        legend_h = 30.0
        top_pad = 42.0
        bot_pad = 44.0 + legend_h
        side_pad = 84.0
        avail_w = max(80.0, w - 2.0 * side_pad)
        avail_h = max(80.0, h - top_pad - bot_pad)
        radius = min(avail_w, avail_h) * 0.44
        cx = w / 2.0
        cy = top_pad + avail_h / 2.0
        angles = [-math.pi / 2.0 + i * (math.pi / 2.0) for i in range(4)]

        # Concentric grid rings (1..4 mm)
        p.setBrush(Qt.NoBrush)
        p.setFont(grid_font)
        for ring in (1.0, 2.0, 3.0, 4.0):
            r = radius * (ring / self.max_val)
            poly = QPolygonF([QPointF(cx + r * math.cos(a), cy + r * math.sin(a)) for a in angles])
            p.setPen(QPen(QColor("#41464e"), 1))
            p.drawPolygon(poly)
            p.setPen(QColor("#858b94"))
            p.drawText(QRectF(cx + 4.0, cy - r - 2.0, 22.0, 14.0), Qt.AlignLeft | Qt.AlignTop, f"{ring:.0f}")

        # Axes and non-overlapping labels
        p.setFont(label_font)
        for i, a in enumerate(angles):
            ex = cx + radius * math.cos(a)
            ey = cy + radius * math.sin(a)
            p.setPen(QPen(QColor("#51565e"), 1))
            p.drawLine(QPointF(cx, cy), QPointF(ex, ey))
            p.setPen(QColor("#e8eaed"))
            text = f"{self.labels[i]}\n{self.current[i]:.2f} mm"
            if i == 0:
                rect = QRectF(cx - 80.0, ey - 42.0, 160.0, 38.0)
                align = Qt.AlignHCenter | Qt.AlignBottom
            elif i == 1:
                rect = QRectF(ex + 8.0, cy - 22.0, max(76.0, w - ex - 10.0), 44.0)
                align = Qt.AlignLeft | Qt.AlignVCenter
            elif i == 2:
                rect = QRectF(cx - 80.0, ey + 5.0, 160.0, 38.0)
                align = Qt.AlignHCenter | Qt.AlignTop
            else:
                rect = QRectF(4.0, cy - 22.0, max(76.0, ex - 10.0), 44.0)
                align = Qt.AlignRight | Qt.AlignVCenter
            p.drawText(rect, align, text)

        def _polygon(vals):
            pts = []
            for v, a in zip(vals, angles):
                r = radius * max(0.0, min(v, self.max_val)) / self.max_val
                pts.append(QPointF(cx + r * math.cos(a), cy + r * math.sin(a)))
            return QPolygonF(pts)

        # Reference KL=0 polygon (dashed teal)
        ref_poly = _polygon(self.ref)
        p.setBrush(QColor(15, 118, 110, 45))
        p.setPen(QPen(QColor("#2dd4bf"), 2, Qt.DashLine))
        p.drawPolygon(ref_poly)

        # Current case polygon
        color_hex = {
            "high": "#ef4444",
            "moderate": "#f59e42",
        }.get(self.risk_level, "#60a5fa")
        qc = QColor(color_hex)
        fill = QColor(qc.red(), qc.green(), qc.blue(), 65)
        cur_poly = _polygon(self.current)
        p.setBrush(fill)
        p.setPen(QPen(qc, 2.2))
        p.drawPolygon(cur_poly)

        # Centered legend at bottom
        fm = QFontMetrics(label_font)
        txt_ref = "KL=0 健康参考"
        txt_cur = "当前病例"
        swatch_w = 24.0
        text_gap = 6.0
        item_gap = 28.0
        w_ref = swatch_w + text_gap + fm.horizontalAdvance(txt_ref)
        w_cur = swatch_w + text_gap + fm.horizontalAdvance(txt_cur)
        total_w = w_ref + item_gap + w_cur
        sx = (w - total_w) / 2.0
        ly = h - 18.0

        p.setPen(QPen(QColor("#2dd4bf"), 2, Qt.DashLine))
        p.drawLine(QPointF(sx, ly), QPointF(sx + swatch_w, ly))
        p.setPen(QColor("#a6adb7"))
        p.drawText(
            QRectF(sx + swatch_w + text_gap, ly - 10.0, fm.horizontalAdvance(txt_ref) + 4.0, 20.0),
            Qt.AlignLeft | Qt.AlignVCenter,
            txt_ref,
        )

        sx2 = sx + w_ref + item_gap
        p.setPen(QPen(qc, 2.2))
        p.drawLine(QPointF(sx2, ly), QPointF(sx2 + swatch_w, ly))
        p.setPen(QColor("#e8eaed"))
        p.drawText(
            QRectF(sx2 + swatch_w + text_gap, ly - 10.0, fm.horizontalAdvance(txt_cur) + 4.0, 20.0),
            Qt.AlignLeft | Qt.AlignVCenter,
            txt_cur,
        )
        p.end()


def _make_kpi_card(title, value, subtitle, accent="#f59e42"):
    card = QtWidgets.QFrame()
    card.setStyleSheet(
        f"QFrame {{ background: #292c31; border: 1px solid #41464e; "
        f"border-left: 4px solid {accent}; border-radius: 6px; padding: 6px; }}"
    )
    vbox = QtWidgets.QVBoxLayout(card)
    vbox.setContentsMargins(10, 8, 10, 8)
    vbox.setSpacing(3)
    t = QtWidgets.QLabel(title)
    t.setStyleSheet("color: #a6adb7; font-size: 9pt; border: none;")
    v = QtWidgets.QLabel(value)
    val_pt = "11.5pt" if len(str(value)) >= 11 else "13pt"
    v.setStyleSheet(f"color: {accent}; font-size: {val_pt}; font-weight: bold; border: none;")
    v.setWordWrap(True)
    s = QtWidgets.QLabel(subtitle)
    s.setStyleSheet("color: #858b94; font-size: 8.5pt; border: none;")
    s.setWordWrap(True)
    vbox.addWidget(t)
    vbox.addWidget(v)
    vbox.addWidget(s)
    return card


class MetricsDialog(QtWidgets.QDialog):
    def __init__(self, metrics, parent=None, summary=None, case_id=None, server_url=None, local_files=None):
        super().__init__(parent)
        self.metrics = metrics or {}
        self.case_id = case_id
        self.server_url = server_url
        self.local_files = dict(local_files or {})
        self._dl_worker = None

        regions = self.metrics.get("regions", {})
        if summary is None and compute_summary_from_regions is not None:
            summary = compute_summary_from_regions(regions)
        self.summary = summary or {
            "regions": regions,
            "compartments": {},
            "areas": [],
            "compartment_mean_th": {},
            "spatial_biomarkers": {},
            "healthy_reference": HEALTHY_REFERENCE,
            "risk": {"level": "low", "label": "低风险 / 结构完整 (Low)", "reasons": []},
        }

        self.setWindowTitle("形态学定量分析与 OA 空间生物标志物报告")

        layout = QtWidgets.QVBoxLayout(self)
        tabs = QtWidgets.QTabWidget(self)
        tabs.addTab(self._build_overview_tab(), "概览与 OA 空间标志物")
        tabs.addTab(self._build_regions_tab(), "20 亚区定量明细")
        tabs.addTab(self._build_compartments_tab(), "四间室汇总与面积审计")
        layout.addWidget(tabs, 1)

        footer = QtWidgets.QHBoxLayout()
        self.export_csv_btn = QtWidgets.QPushButton("导出 CSV")
        self.export_csv_btn.clicked.connect(self._export_csv)
        footer.addWidget(self.export_csv_btn)

        self.export_pdf_btn = QtWidgets.QPushButton("导出 A4 报告 (PDF)")
        self.export_pdf_btn.clicked.connect(lambda: self._export_report("report_pdf", "PDF (*.pdf)", "pdf"))
        self.export_pdf_btn.setEnabled(bool(self.case_id and self.server_url))
        footer.addWidget(self.export_pdf_btn)

        self.export_png_btn = QtWidgets.QPushButton("导出报告图 (PNG)")
        self.export_png_btn.clicked.connect(lambda: self._export_report("report_png", "PNG (*.png)", "png"))
        self.export_png_btn.setEnabled(bool(self.case_id and self.server_url))
        footer.addWidget(self.export_png_btn)

        footer.addStretch()
        note = QtWidgets.QLabel("仅限科研参考 · 缺损区零厚度参与平均")
        note.setStyleSheet("color: #858b94;")
        footer.addWidget(note)
        close_btn = QtWidgets.QPushButton("关闭")
        close_btn.clicked.connect(self.accept)
        footer.addWidget(close_btn)
        layout.addLayout(footer)

        self.layout().activate()
        hint = self.sizeHint()
        target_w = max(1220, hint.width())
        target_h = max(780, hint.height())
        screen = (parent.screen() if parent is not None and hasattr(parent, "screen") else None) or QtWidgets.QApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            target_w = min(target_w, int(avail.width() * 0.94))
            target_h = min(target_h, int(avail.height() * 0.92))
        self.resize(target_w, target_h)
        self.setMinimumSize(min(1060, target_w), min(680, target_h))

    def _build_overview_tab(self):
        tab = QtWidgets.QWidget()
        vbox = QtWidgets.QVBoxLayout(tab)

        bm = self.summary.get("spatial_biomarkers", {})
        risk = self.summary.get("risk", {})
        kl = self.summary.get("kl_prediction")
        risk_color = {"high": "#ef4444", "moderate": "#f59e42"}.get(risk.get("level"), "#2dbe50")

        g_cmtc = bm.get("grad_cMTC_vs_periMTC")
        g_ccmfc = bm.get("grad_ccMFC_vs_periMFC")
        cv_fc = bm.get("thick_cv_FC")
        max_roi = bm.get("max_fcl_roi") or "—"
        max_fcl = bm.get("max_fcl_percent")
        tot_vol = bm.get("total_cartilage_volume_cm3")
        wb_med = bm.get("wb_medial_mean_th")
        wb_lat = bm.get("wb_lateral_mean_th")
        wb_ratio = bm.get("wb_lat_med_ratio")

        if kl is not None:
            kl_g = int(kl["predicted_kl"])
            kl_col = "#ef4444" if kl_g >= 3 else ("#f59e42" if kl_g == 2 else "#2dbe50")
            card1 = _make_kpi_card(
                "AI 推断 KL 分级（科研参考）",
                f"KL-{kl_g}（期望 {kl['expected_kl']:.2f}）",
                f"P(KL≥2) {kl['prob_kl_ge2']*100:.0f}% · P(KL≥3) {kl['prob_kl_ge3']*100:.0f}%",
                kl_col,
            )
        else:
            card1 = _make_kpi_card(
                "结构退变风险评估",
                risk.get("label", "—"),
                f"异常缺损亚区 (FCL≥5%)：{bm.get('n_rois_fcl_ge5', 0)} / 20",
                risk_color,
            )

        cards = QtWidgets.QHBoxLayout()
        cards.addWidget(card1)
        cards.addWidget(_make_kpi_card(
            "内侧中央-边缘梯度 (mm)",
            f"{g_cmtc:+.2f} / {g_ccmfc:+.2f}" if g_cmtc is not None and g_ccmfc is not None else "—",
            "内侧胫骨中央 / 内侧股骨核心（健康参考 +0.85 / +0.19）",
            "#ef4444" if (g_ccmfc is not None and g_ccmfc <= -0.35) else "#2dd4bf",
        ))
        cards.addWidget(_make_kpi_card(
            "最重缺损与股骨变异度",
            f"{roi_zh(max_roi)} {max_fcl:.1f}%" if max_fcl is not None else "—",
            f"股骨空间 CV={cv_fc:.3f}" if cv_fc is not None else "股骨空间 CV=—",
            "#f59e42" if (max_fcl is not None and max_fcl >= 5.0) else "#2dbe50",
        ))
        cards.addWidget(_make_kpi_card(
            "承重区内/外厚度与总体积",
            f"{wb_med:.2f} / {wb_lat:.2f} mm" if wb_med is not None and wb_lat is not None else "—",
            (f"外/内比 {wb_ratio:.2f} · 总体积 {tot_vol:.2f} cm³"
             if wb_ratio is not None and tot_vol is not None else "—"),
            "#60a5fa",
        ))
        vbox.addLayout(cards)

        split = QtWidgets.QHBoxLayout()
        radar_box = QtWidgets.QGroupBox("四间室厚度雷达图（对比 KL=0 健康参考）")
        radar_lay = QtWidgets.QVBoxLayout(radar_box)
        radar_lay.setContentsMargins(8, 8, 8, 12)
        radar_lay.addWidget(CompartmentRadarWidget(
            self.summary.get("compartment_mean_th", {}),
            (self.summary.get("healthy_reference") or {}).get("compartment_mean_th_mm"),
            risk.get("level", "low"),
        ))
        split.addWidget(radar_box, 4)

        bm_box = QtWidgets.QGroupBox("OA 核心空间生物标志物")
        bm_lay = QtWidgets.QVBoxLayout(bm_box)
        ref_bm = (self.summary.get("healthy_reference") or {}).get("spatial_biomarkers", {})
        keys = [
            ("grad_cMTC_vs_periMTC", "内侧胫骨中央-边缘梯度", "mm"),
            ("grad_ccMFC_vs_periMFC", "内侧股骨中央-边缘梯度", "mm"),
            ("rel_aLFC_Th", "外侧股骨前区相对厚度", "比值"),
            ("rel_ccMFC_Th", "内侧股骨中央核心区相对厚度", "比值"),
            ("thick_cv_FC", "股骨厚度空间变异系数 (CV)", "比值"),
        ]
        table = QtWidgets.QTableWidget(len(keys), 4)
        table.setAlternatingRowColors(True)
        table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        table.setWordWrap(False)
        table.setTextElideMode(Qt.ElideNone)
        table.verticalHeader().setVisible(False)
        table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        table.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        headers = ["空间标志物", "当前值", "健康中位 [IQR]", "单位"]
        table.setHorizontalHeaderLabels(headers)

        cur_txts = []
        ref_txts = []
        for row, (k, label, unit) in enumerate(keys):
            val = bm.get(k)
            ref = ref_bm.get(k, {})
            iqr = ref.get("iqr") or [None, None]
            cur_txt = _fmt(val, 3)
            ref_txt = (
                f"{ref['median']:.2f} [{iqr[0]:.2f}, {iqr[1]:.2f}]"
                if "median" in ref and iqr[0] is not None else "—"
            )
            cur_txts.append(cur_txt)
            ref_txts.append(ref_txt)
            table.setItem(row, 0, QtWidgets.QTableWidgetItem(label))
            cur_item = QtWidgets.QTableWidgetItem(cur_txt)
            cur_item.setTextAlignment(Qt.AlignCenter)
            table.setItem(row, 1, cur_item)
            ref_item = QtWidgets.QTableWidgetItem(ref_txt)
            ref_item.setTextAlignment(Qt.AlignCenter)
            table.setItem(row, 2, ref_item)
            unit_item = QtWidgets.QTableWidgetItem(unit)
            unit_item.setTextAlignment(Qt.AlignCenter)
            table.setItem(row, 3, unit_item)

        fm = table.fontMetrics()
        hfm = table.horizontalHeader().fontMetrics()
        w0 = max([hfm.horizontalAdvance(headers[0])] + [fm.horizontalAdvance(lbl) for _, lbl, _ in keys]) + 26
        w1 = max([hfm.horizontalAdvance(headers[1])] + [fm.horizontalAdvance(txt) for txt in cur_txts]) + 22
        w2 = max([hfm.horizontalAdvance(headers[2])] + [fm.horizontalAdvance(txt) for txt in ref_txts]) + 22
        w3 = max([hfm.horizontalAdvance(headers[3])] + [fm.horizontalAdvance(u) for _, _, u in keys]) + 20

        header = table.horizontalHeader()
        for col, col_w in ((1, w1), (2, w2), (3, w3)):
            header.setSectionResizeMode(col, QtWidgets.QHeaderView.Fixed)
            table.setColumnWidth(col, col_w)
        header.setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        table.setMinimumWidth(w0 + w1 + w2 + w3 + 12)

        row_h = max(30, fm.height() + 12)
        hdr_h = max(32, hfm.height() + 16)
        table.verticalHeader().setDefaultSectionSize(row_h)
        for row in range(len(keys)):
            table.setRowHeight(row, row_h)
        header.setFixedHeight(hdr_h)
        exact_h = hdr_h + len(keys) * row_h + 2 * table.frameWidth() + 4
        table.setFixedHeight(exact_h)
        bm_lay.addWidget(table)
        bm_lay.addStretch(1)

        reasons = risk.get("reasons") or []
        if reasons:
            rlabel = QtWidgets.QLabel("风险判定依据：" + "；".join(reasons))
            rlabel.setWordWrap(True)
            rlabel.setStyleSheet("color: #a6adb7; padding-top: 4px;")
            bm_lay.addWidget(rlabel)

        split.addWidget(bm_box, 7)
        vbox.addLayout(split, 1)

        if kl is not None:
            vbox.addWidget(self._build_kl_panel(kl))
        return tab

    def _build_kl_panel(self, kl):
        box = QtWidgets.QGroupBox("AI 推断 X 线 KL 分级（0–4 概率分布与驱动特征 · 仅限科研参考）")
        hbox = QtWidgets.QHBoxLayout(box)

        probs_lay = QtWidgets.QVBoxLayout()
        probs_map = kl.get("class_probabilities") or {}
        pred_kl = int(kl["predicted_kl"])
        for g in range(5):
            row = QtWidgets.QHBoxLayout()
            lbl = QtWidgets.QLabel(f"KL-{g}")
            lbl.setFixedWidth(42)
            lbl.setStyleSheet(
                f"color: {'#f59e42' if g == pred_kl else '#a6adb7'}; "
                f"font-weight: {'bold' if g == pred_kl else 'normal'};"
            )
            bar = QtWidgets.QProgressBar()
            bar.setRange(0, 1000)
            p_val = float(probs_map.get(str(g), 0.0))
            bar.setValue(int(round(p_val * 1000)))
            bar.setFormat(f"{p_val * 100:.1f}%")
            bar.setFixedHeight(18)
            chunk_col = "#ef4444" if (g == pred_kl and g >= 3) else ("#f59e42" if g == pred_kl else "#4b6b8a")
            bar.setStyleSheet(
                f"QProgressBar {{ background: #1e2024; border: 1px solid #41464e; border-radius: 3px; color: #e8eaed; text-align: center; }}"
                f"QProgressBar::chunk {{ background: {chunk_col}; border-radius: 2px; }}"
            )
            row.addWidget(lbl)
            row.addWidget(bar, 1)
            probs_lay.addLayout(row)

        cum_lbl = QtWidgets.QLabel(
            f"累积概率：P(KL≥2)={kl['prob_kl_ge2']*100:.1f}% · "
            f"P(KL≥3)={kl['prob_kl_ge3']*100:.1f}% · "
            f"P(KL≥4)={kl['prob_kl_ge4']*100:.1f}%"
        )
        cum_lbl.setWordWrap(True)
        cum_lbl.setStyleSheet("color: #e8eaed; padding-top: 2px;")
        probs_lay.addWidget(cum_lbl)
        hbox.addLayout(probs_lay, 4)

        drv_lay = QtWidgets.QVBoxLayout()
        drv_title = QtWidgets.QLabel("主要驱动特征（KL≥3 对数几率贡献）：")
        drv_title.setStyleSheet("color: #a6adb7; font-weight: bold;")
        drv_lay.addWidget(drv_title)
        for item in (kl.get("top_contributors") or [])[:4]:
            val = item.get("value")
            val_txt = _fmt(val, 2, f" {item.get('unit', '')}".rstrip()) if val is not None else "缺失(已插补)"
            inc = item.get("direction") == "increase_risk"
            arrow = "↑ 推高分级" if inc else "↓ 降低分级"
            col = "#f87171" if inc else "#34d399"
            line = QtWidgets.QLabel(f"• {item['label']}（{val_txt}）  <span style='color:{col}'>{arrow} ({item['contribution']:+.2f})</span>")
            line.setTextFormat(Qt.RichText)
            line.setWordWrap(True)
            drv_lay.addWidget(line)
        oof = ((kl.get("validation_metrics") or {}).get("oof_5fold_combined") or {})
        if oof:
            v_lbl = QtWidgets.QLabel(
                f"模型校验 (n={oof.get('n', '—')}, 5折OOF)："
                f"AUC(≥3)={oof.get('auc_kl_ge3', '—')} · AUC(≥2)={oof.get('auc_kl_ge2', '—')} · ±1级={oof.get('within_1_grade_pct', '—')}%"
            )
            v_lbl.setWordWrap(True)
            v_lbl.setStyleSheet("color: #858b94; font-size: 8.5pt; padding-top: 4px;")
            drv_lay.addWidget(v_lbl)
        drv_lay.addStretch()
        hbox.addLayout(drv_lay, 5)
        return box

    def _build_regions_tab(self):
        tab = QtWidgets.QWidget()
        vbox = QtWidgets.QVBoxLayout(tab)
        regions = self.summary.get("regions") or self.metrics.get("regions", {})
        ordered = [r for r in ROIS if r in regions] + [r for r in regions if r not in ROIS]
        table = QtWidgets.QTableWidget(len(ordered), 5)
        table.setAlternatingRowColors(True)
        table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        table.setHorizontalHeaderLabels(["软骨亚区", "FCL (%)", "平均厚度 (mm)", "覆盖面积 cAB (mm²)", "体积 (mm³)"])
        table.verticalHeader().setVisible(False)
        table.setTextElideMode(Qt.ElideNone)
        table.setSortingEnabled(False)

        for row, roi in enumerate(ordered):
            values = regions.get(roi) or {}
            table.setItem(row, 0, QtWidgets.QTableWidgetItem(roi_zh(roi)))
            for col, key in enumerate(("FCL", "Mean Thickness", "Surface Area", "Volume"), 1):
                val = values.get(key)
                item = _NumericTableItem(_fmt(val, 4), float(val) if val is not None else -1e18)
                if key == "FCL" and val is not None:
                    fv = float(val)
                    if fv >= 20.0:
                        item.setBackground(QColor(159, 18, 57, 130))
                        item.setForeground(QColor("#fecdd3"))
                    elif fv >= 5.0:
                        item.setBackground(QColor(180, 83, 9, 120))
                        item.setForeground(QColor("#fde68a"))
                    else:
                        item.setForeground(QColor("#6ee7b7"))
                table.setItem(row, col, item)
        table.setSortingEnabled(True)
        r_hdr = table.horizontalHeader()
        r_hdr.setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        r_hdr.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeToContents)
        vbox.addWidget(table, 1)
        hint = QtWidgets.QLabel("色标说明：绿色 FCL < 5%（正常） · 橙色 5% ≤ FCL < 20%（轻中度缺损） · 红色 FCL ≥ 20%（重度缺损）；点击列头可排序。")
        hint.setStyleSheet("color: #a6adb7;")
        vbox.addWidget(hint)
        return tab

    def _build_compartments_tab(self):
        tab = QtWidgets.QWidget()
        vbox = QtWidgets.QVBoxLayout(tab)

        comp_box = QtWidgets.QGroupBox("四大聚合间室定量指标（合并表面域去重计算）")
        comp_lay = QtWidgets.QVBoxLayout(comp_box)
        comps = self.summary.get("compartments") or {}
        comp_keys = [c for c in COMPARTMENTS if c in comps] + [c for c in comps if c not in COMPARTMENTS]
        ctable = QtWidgets.QTableWidget(len(comp_keys), 5)
        ctable.setAlternatingRowColors(True)
        ctable.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        ctable.setHorizontalHeaderLabels(["间室", "FCL (%)", "平均厚度 (mm)", "覆盖面积 cAB (mm²)", "体积 (mm³)"])
        ctable.verticalHeader().setVisible(False)
        for row, comp in enumerate(comp_keys):
            vals = comps.get(comp) or {}
            ctable.setItem(row, 0, QtWidgets.QTableWidgetItem(compartment_zh(comp)))
            for col, key in enumerate(("FCL", "Mean Thickness", "Surface Area", "Volume"), 1):
                ctable.setItem(row, col, QtWidgets.QTableWidgetItem(_fmt(vals.get(key), 4)))
        c_hdr = ctable.horizontalHeader()
        c_hdr.setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        c_hdr.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeToContents)
        ctable.setMaximumHeight(180)
        comp_lay.addWidget(ctable)
        vbox.addWidget(comp_box)

        area_box = QtWidgets.QGroupBox("20 亚区软骨下骨面积审计表（tAB = cAB + dAB）")
        area_lay = QtWidgets.QVBoxLayout(area_box)
        areas = self.summary.get("areas") or []
        atable = QtWidgets.QTableWidget(len(areas), 5)
        atable.setAlternatingRowColors(True)
        atable.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        atable.verticalHeader().setVisible(False)
        atable.setTextElideMode(Qt.ElideNone)
        atable.setHorizontalHeaderLabels(["软骨亚区", "总面积 tAB (mm²)", "覆盖面积 cAB (mm²)", "裸露面积 dAB (mm²)", "FCL (%)"])
        for row, item in enumerate(areas):
            atable.setItem(row, 0, QtWidgets.QTableWidgetItem(roi_zh(item.get("ROI", ""))))
            atable.setItem(row, 1, QtWidgets.QTableWidgetItem(_fmt(item.get("tAB_mm2"), 3)))
            atable.setItem(row, 2, QtWidgets.QTableWidgetItem(_fmt(item.get("cAB_mm2"), 3)))
            atable.setItem(row, 3, QtWidgets.QTableWidgetItem(_fmt(item.get("dAB_mm2"), 3)))
            atable.setItem(row, 4, QtWidgets.QTableWidgetItem(_fmt(item.get("FCL_percent"), 3)))
        a_hdr = atable.horizontalHeader()
        a_hdr.setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        a_hdr.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeToContents)
        area_lay.addWidget(atable)
        vbox.addWidget(area_box, 1)
        return tab

    def _export_csv(self):
        default_name = f"knee_morphometrics_{self.case_id or 'case'}.csv"
        save_path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "导出定量结果 CSV", default_name, "CSV (*.csv)")
        if not save_path:
            return
        try:
            with open(save_path, "w", encoding="utf-8-sig", newline="") as f:
                w = csv.writer(f)
                w.writerow(["类型", "中文名称", "标准代号", "FCL(%)", "MeanThickness(mm)", "cAB(mm2)", "Volume(mm3)"])
                regions = self.summary.get("regions") or {}
                for roi in [r for r in ROIS if r in regions] + [r for r in regions if r not in ROIS]:
                    v = regions[roi]
                    w.writerow(["ROI20", roi_zh(roi), roi, v.get("FCL"), v.get("Mean Thickness"), v.get("Surface Area"), v.get("Volume")])
                for comp, v in (self.summary.get("compartments") or {}).items():
                    w.writerow(["Compartment", compartment_zh(comp), comp, v.get("FCL"), v.get("Mean Thickness"), v.get("Surface Area"), v.get("Volume")])
                for k, v in (self.summary.get("spatial_biomarkers") or {}).items():
                    w.writerow(["Biomarker", k, k, v, "", "", ""])
                kl = self.summary.get("kl_prediction")
                if kl is not None:
                    w.writerow(["KL_Prediction", "预测 KL 分级", "predicted_kl", kl.get("predicted_kl"), "", "", ""])
                    w.writerow(["KL_Prediction", "期望 KL 分级", "expected_kl", kl.get("expected_kl"), "", "", ""])
                    for key in ("prob_kl_ge2", "prob_kl_ge3", "prob_kl_ge4"):
                        w.writerow(["KL_Prediction", key, key, kl.get(key), "", "", ""])
                    for g, pv in (kl.get("class_probabilities") or {}).items():
                        w.writerow(["KL_Prediction", f"KL-{g} 概率", f"prob_kl_{g}", pv, "", "", ""])
            QtWidgets.QMessageBox.information(self, "导出成功", f"已导出：{save_path}")
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "导出失败", str(exc))

    def _export_report(self, artifact_name, file_filter, ext):
        if self._dl_worker is not None and self._dl_worker.isRunning():
            return
        default_name = f"clinical_report_{self.case_id or 'case'}.{ext}"
        save_path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "保存一页式定量报告", default_name, file_filter)
        if not save_path:
            return
        self._pending_save_path = save_path
        self.export_pdf_btn.setEnabled(False)
        self.export_png_btn.setEnabled(False)
        cache_dir = str(Path(__file__).resolve().parents[1] / "cache")
        self._dl_worker = ReportDownloadWorker(
            self.case_id, artifact_name, cache_dir, self.server_url, parent=self
        )
        self._dl_worker.downloaded.connect(self._on_report_downloaded)
        self._dl_worker.failed.connect(self._on_report_failed)
        self._dl_worker.finished.connect(self._on_report_finished)
        self._dl_worker.start()

    def _on_report_downloaded(self, cached_path):
        try:
            shutil.copy2(cached_path, self._pending_save_path)
            ans = QtWidgets.QMessageBox.question(
                self, "报告已导出", f"报告已保存至：\n{self._pending_save_path}\n\n是否立即打开？"
            )
            if ans == QtWidgets.QMessageBox.Yes:
                QDesktopServices.openUrl(QUrl.fromLocalFile(self._pending_save_path))
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "保存失败", str(exc))

    def _on_report_failed(self, err):
        QtWidgets.QMessageBox.warning(self, "报告生成失败", err)

    def _on_report_finished(self):
        self.export_pdf_btn.setEnabled(bool(self.case_id and self.server_url))
        self.export_png_btn.setEnabled(bool(self.case_id and self.server_url))
        if self._dl_worker is not None:
            old = self._dl_worker
            self._dl_worker = None
            old.deleteLater()
