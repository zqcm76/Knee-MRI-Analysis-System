from PyQt5 import QtWidgets
from PyQt5.QtCore import Qt, pyqtSignal


class TaskProgressDialog(QtWidgets.QDialog):
    """Non-modal stage progress dialog with collapsible live backend log viewer."""

    canceled = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("MRI 处理任务")
        self.setWindowModality(Qt.NonModal)
        self.setMinimumWidth(500)
        self._cancel_emitted = False

        layout = QtWidgets.QVBoxLayout(self)
        self.label = QtWidgets.QLabel("")
        self.label.setWordWrap(True)
        layout.addWidget(self.label)

        self.bar = QtWidgets.QProgressBar()
        self.bar.setRange(0, 5)
        self.bar.setValue(0)
        layout.addWidget(self.bar)

        self.log_view = QtWidgets.QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(400)
        self.log_view.setMinimumHeight(180)
        self.log_view.setStyleSheet(
            'QPlainTextEdit { font-family: "Consolas", "Courier New", monospace; '
            'font-size: 9pt; background: #191b1f; color: #d1d5db; border: 1px solid #41464e; }'
        )
        self.log_view.setPlaceholderText("展开后将自动轮询后端任务日志…")
        self.log_view.hide()
        layout.addWidget(self.log_view)

        btns = QtWidgets.QHBoxLayout()
        self.log_toggle = QtWidgets.QPushButton("显示运行日志")
        self.log_toggle.setCheckable(True)
        self.log_toggle.toggled.connect(self._toggle_log)
        btns.addWidget(self.log_toggle)
        btns.addStretch()
        self.stop_btn = QtWidgets.QPushButton("停止等待")
        self.stop_btn.clicked.connect(self._emit_cancel)
        btns.addWidget(self.stop_btn)
        layout.addLayout(btns)

    def _toggle_log(self, visible):
        self.log_view.setVisible(visible)
        self.log_toggle.setText("隐藏运行日志" if visible else "显示运行日志")
        self.adjustSize()

    def _emit_cancel(self):
        if not self._cancel_emitted:
            self._cancel_emitted = True
            self.canceled.emit()

    def setValue(self, value):
        self.bar.setValue(int(value))

    def setLabelText(self, text):
        self.label.setText(str(text))

    def is_log_visible(self):
        return self.log_toggle.isChecked() and self.isVisible()

    def set_log_text(self, text):
        sb = self.log_view.verticalScrollBar()
        at_bottom = sb.value() >= sb.maximum() - 4
        self.log_view.setPlainText(text or "（暂无日志输出）")
        if at_bottom:
            sb.setValue(sb.maximum())

    def closeEvent(self, event):
        self._emit_cancel()
        super().closeEvent(event)

    def reject(self):
        self._emit_cancel()
        super().reject()
