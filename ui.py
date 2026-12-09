import webbrowser
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSplitter,
)

from viewers import InputViewer, MDViewer


class MainWindowUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Document Scanning & Translation")
        self.setGeometry(100, 100, 1400, 800)
        self.statusBar().showMessage("Welcome!")

        self._setup_menus()
        self._setup_views()
        self._setup_toolbar()

    def _add_action(self, menu, text: str, enabled: bool = True) -> QAction:
        action = QAction(text, self)
        action.setEnabled(enabled)
        menu.addAction(action)
        return action

    def _setup_menus(self):
        menu = self.menuBar()
        file_menu = menu.addMenu("&File")
        self.open_action = self._add_action(file_menu, "&Open")
        self.load_json_action = self._add_action(file_menu, "Load OCR JSON...")
        self.save_action = self._add_action(file_menu, "&Save", enabled=False)
        file_menu.addSeparator()
        exit_action = self._add_action(file_menu, "&Exit")
        exit_action.triggered.connect(QApplication.instance().quit)

        about_menu = menu.addMenu("&About")
        home_action = self._add_action(about_menu, "&Home")
        home_action.triggered.connect(lambda: webbrowser.open("https://github.com"))

        issues_action = self._add_action(about_menu, "&Issues")
        issues_action.triggered.connect(lambda: webbrowser.open("https://github.com"))

        about_menu.addSeparator()
        about_action = self._add_action(about_menu, "&About")
        about_action.triggered.connect(
            lambda: QMessageBox.information(
                self, "About", "Made by: KNR Stephan - MA8N8W\nPowered by: Python and PyQt6\n2026\n\nContains AI Generated Code"
            )
        )

    def _setup_views(self):
        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setHandleWidth(1)
        self.setCentralWidget(self.splitter)

        self.input_viewer = InputViewer()
        self.md_viewers = {
            "ocr": MDViewer("ocr", "2. OCR Output"),
            "mt": MDViewer("mt", "3. Initial Translation"),
            "llm": MDViewer("llm", "4. LLM Verified Translation"),
        }
        self.viewers = {"input": self.input_viewer, **self.md_viewers}
        self.view_buttons: dict[str, QPushButton] = {}

        for idx, (stage_id, viewer) in enumerate(self.viewers.items(), start=1):
            btn = QPushButton(str(idx))
            btn.setFixedWidth(25)
            btn.setCheckable(True)
            btn.setChecked(stage_id == "input")
            btn.toggled.connect(viewer.setVisible)
            viewer.closed_requested.connect(lambda sid: self.view_buttons[sid].setChecked(False))
            viewer.setVisible(stage_id == "input")
            self.splitter.addWidget(viewer)
            self.view_buttons[stage_id] = btn

        self.splitter.setSizes([500, 300, 300, 300])

    def _setup_toolbar(self):
        self.ocr_engine_combo = QComboBox()
        self.ocr_engine_combo.setFixedWidth(90)
        self.ocr_engine_combo.addItems(["TesseractCLI", "EasyOCR", "RapidOCR"])

        self.ocr_config_combo = QComboBox()
        self.ocr_config_combo.setFixedWidth(90)
        self.ocr_config_combo.setDisabled(True)

        self.ocr_hint_combo = QComboBox()
        self.ocr_hint_combo.setFixedWidth(90)
        self.ocr_hint_combo.setDisabled(True)

        self.ocr_start_button = QPushButton("Start")
        self.ocr_start_button.setDisabled(True)

        self.trans_lang_combo = QComboBox()
        self.trans_lang_combo.setFixedWidth(90)
        self.trans_lang_combo.setDisabled(True)

        self.trans_start_button = QPushButton("Start")
        self.trans_start_button.setDisabled(True)

        self.sync_scroll_btn = QPushButton("Synced Scrolling")
        self.sync_scroll_btn.setCheckable(True)

        ocr_box = QGroupBox("Optical Character Recognition")
        ocr_layout = QGridLayout(ocr_box)
        ocr_layout.setContentsMargins(8, 0, 8, 8)
        ocr_layout.setVerticalSpacing(1)
        for col, (lbl, widget) in enumerate([
            ("Engine:", self.ocr_engine_combo),
            ("Configuration:", self.ocr_config_combo),
            ("Hint:", self.ocr_hint_combo),
        ]):
            ocr_layout.addWidget(QLabel(lbl), 0, col)
            ocr_layout.addWidget(widget, 1, col)
        ocr_layout.addWidget(self.ocr_start_button, 1, 3)

        trans_box = QGroupBox("Translation")
        trans_layout = QGridLayout(trans_box)
        trans_layout.setContentsMargins(8, 0, 8, 8)
        trans_layout.setVerticalSpacing(1)
        trans_layout.addWidget(QLabel("Language:"), 0, 0)
        trans_layout.addWidget(self.trans_lang_combo, 1, 0)
        trans_layout.addWidget(self.trans_start_button, 1, 1)

        views_box = QGroupBox("Views")
        views_layout = QHBoxLayout(views_box)
        for btn in self.view_buttons.values():
            views_layout.addWidget(btn)
        views_layout.addWidget(self.sync_scroll_btn)

        toolbar = self.addToolBar("Main Toolbar")
        toolbar.layout().setSpacing(4)
        for box in (ocr_box, trans_box, views_box):
            toolbar.addWidget(box)
