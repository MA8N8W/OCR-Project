import webbrowser
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QAction, QGuiApplication, QPalette
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QRadioButton,
    QSizePolicy,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from llm_translation import DEFAULT_BASE_URL, default_prompt_placeholder
from viewers import BaseViewer, InputViewer, MDViewer


class PromptDropdown(QComboBox):
    """Looks like a dropdown, but opens the prompt drawer instead of a list."""

    popup_requested = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.addItem("")

    def showPopup(self):
        self.popup_requested.emit()


class MainWindowUI(QMainWindow):
    def __init__(self):
        super().__init__()
        palette = QGuiApplication.palette()
        self.accent_color = palette.color(QPalette.ColorRole.Accent)
        self.fallback_color = palette.color(QPalette.ColorRole.Highlight)
        self.accent_hex = self.accent_color.name()

        self.setWindowTitle("Document Scanning & Translation")
        self.setGeometry(100, 100, 1400, 800)
        self.statusBar().showMessage("Welcome!")

        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setHandleWidth(1)
        self.setCentralWidget(self.splitter)

        self._setup_menus()
        self._setup_views()
        self._setup_toolbar()

    def _setup_menus(self):
        menu = self.menuBar()
        self.open_action = QAction("&Open", self)
        self.load_json_action = QAction("Load JSON...", self)
        self.save_scanned_action = QAction("Save Scanned", self)
        self.save_translated_action = QAction("Save Translated", self)
        self.save_scanned_action.setEnabled(False)
        self.save_translated_action.setEnabled(False)

        button_exit = QAction("&Exit", self)
        button_exit.triggered.connect(QApplication.instance().quit)
        button_home = QAction("&Home", self)
        button_home.triggered.connect(lambda: webbrowser.open("https://github.com"))
        button_issues = QAction("&Issues", self)
        button_issues.triggered.connect(lambda: webbrowser.open("https://github.com"))
        button_about = QAction("&About", self)
        button_about.triggered.connect(self.about_triggered)

        file_menu = menu.addMenu("&File")
        file_menu.addAction(self.open_action)
        file_menu.addAction(self.load_json_action)
        save_menu = file_menu.addMenu("&Save")
        save_menu.addAction(self.save_scanned_action)
        save_menu.addAction(self.save_translated_action)
        file_menu.addSeparator()
        file_menu.addAction(button_exit)

        about_menu = menu.addMenu("&About")
        about_menu.addAction(button_home)
        about_menu.addAction(button_issues)
        about_menu.addSeparator()
        about_menu.addAction(button_about)

    def _setup_views(self):
        self.view_button_1 = QPushButton("1")
        self.view_button_2 = QPushButton("2")
        self.view_button_3 = QPushButton("3")
        for btn in (self.view_button_1, self.view_button_2, self.view_button_3):
            btn.setFixedWidth(25)
            btn.setCheckable(True)
        self.view_button_1.setChecked(True)

        self.view_synced_scrolling = QPushButton("Synced Scrolling")
        self.view_synced_scrolling.setCheckable(True)
        self.view_synced_scrolling.setChecked(False)

        self.input_viewer = InputViewer()
        self.ocr_viewer = MDViewer("ocr", "2. OCR Output")
        self.translation_viewer = MDViewer("mt", "3. Initial Translation")
        self.viewers: dict[str, BaseViewer] = {
            "input": self.input_viewer,
            "ocr": self.ocr_viewer,
            "mt": self.translation_viewer,
        }
        self.view_toggle_buttons: dict[str, QPushButton] = {
            "input": self.view_button_1,
            "ocr": self.view_button_2,
            "mt": self.view_button_3,
        }
        self.md_viewers: list[MDViewer] = [self.ocr_viewer, self.translation_viewer]
        self.md_viewers_by_stage: dict[str, MDViewer] = {v.stage_id: v for v in self.md_viewers}

        for stage_id, viewer in self.viewers.items():
            self.splitter.addWidget(viewer)
            self.view_toggle_buttons[stage_id].toggled.connect(viewer.setVisible)
            viewer.setVisible(self.view_toggle_buttons[stage_id].isChecked())
        self.splitter.setSizes([500, 300, 300, 300])

    def _setup_toolbar(self):
        # OCR & VLM widgets
        self.ocr_engine_combo = QComboBox()
        self.ocr_engine_combo.setFixedWidth(100)
        self.ocr_engine_combo.addItems(["TesseractCLI", "EasyOCR", "RapidOCR"])

        self.ocr_config_combo = QComboBox()
        self.ocr_config_combo.setFixedWidth(100)
        self.ocr_config_combo.setDisabled(True)

        self.ocr_hint_input = QLineEdit()
        self.ocr_hint_input.setFixedWidth(100)
        self.ocr_hint_input.setToolTip("OCR language code, such as eng for TesseractCLI or en for EasyOCR and RapidOCR.")
        self.ocr_hint_input.setPlaceholderText("eng")

        self.ocr_mode_radio = QRadioButton("OCR")
        self.vlm_mode_radio = QRadioButton("VLM")
        self.ocr_mode_radio.setChecked(True)

        self.vlm_model_combo = QComboBox()
        self.vlm_model_combo.setFixedWidth(100)
        self.vlm_model_combo.addItem("GraniteDocling", "granite_docling")
        self.vlm_model_combo.addItem("SmolDocling", "smoldocling")

        self.vlm_device_combo = QComboBox()
        self.vlm_device_combo.setFixedWidth(100)
        self.vlm_device_combo.addItems(["Auto", "CPU", "CUDA"])

        self.extract_pictures_checkbox = QCheckBox("Extract Images")
        self.extract_pictures_checkbox.setToolTip("Preserve detected picture regions for export. Not all pictures may be detected.")

        self.ocr_start_button = QPushButton("Start")
        self.ocr_start_button.setDisabled(True)

        # Translation widgets
        self.translation_url_edit = QLineEdit(DEFAULT_BASE_URL)
        self.translation_url_edit.setFixedWidth(150)
        self.translation_url_edit.setToolTip("Base URL of an OpenAI compatible provider (e.g. Ollama)")

        self.translation_model_combo = QComboBox()
        self.translation_model_combo.setFixedWidth(150)

        self.translation_refresh_button = QPushButton("⟳")
        self.translation_refresh_button.setFixedWidth(28)
        self.translation_refresh_button.setToolTip("Refresh the model list")

        self.translation_source_edit = QLineEdit()
        self.translation_source_edit.setFixedWidth(100)
        self.translation_source_edit.setPlaceholderText("Optional")

        self.translation_target_edit = QLineEdit()
        self.translation_target_edit.setFixedWidth(100)
        self.translation_target_edit.setPlaceholderText("e.g. English")

        self.translation_start_button = QPushButton("Start")
        self.translation_disable_thinking_checkbox = QCheckBox("Disable Thinking")
        self.translation_disable_thinking_checkbox.setToolTip(
            "Stop reasoning models from thinking before answering. Generally Faster."
        )
        self.translation_prompt_edit = QPlainTextEdit()
        self.translation_prompt_edit.setPlaceholderText(default_prompt_placeholder())

        # Drawer: a popup under the toolbar, so opening it never resizes the toolbar.
        self.translation_prompt_drawer = QFrame(self, Qt.WindowType.Popup)
        self.translation_prompt_drawer.setFrameShape(QFrame.Shape.StyledPanel)
        drawer_layout = QVBoxLayout(self.translation_prompt_drawer)
        drawer_layout.setContentsMargins(4, 4, 4, 4)
        drawer_layout.addWidget(QLabel("System prompt override (leave empty to use the default):"))
        drawer_layout.addWidget(self.translation_prompt_edit)

        self.translation_prompt_button = PromptDropdown()
        self.translation_prompt_button.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.translation_prompt_button.setMinimumContentsLength(10)
        self.translation_prompt_button.setMinimumWidth(200)
        self.translation_prompt_button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.translation_prompt_button.setToolTip("Click to edit the system prompt")

        # OCR GroupBox layout
        toolbar_groupbox_ocr = QGroupBox("Optical Character Recognition")
        ocr_grid = QGridLayout(toolbar_groupbox_ocr)
        ocr_grid.setContentsMargins(8, 0, 8, 8)
        ocr_grid.setVerticalSpacing(3)
        ocr_grid.setHorizontalSpacing(ocr_grid.horizontalSpacing() + 2 if ocr_grid.horizontalSpacing() >= 0 else 8)

        self.ocr_controls = QWidget()
        ocr_layout = QHBoxLayout(self.ocr_controls)
        ocr_layout.setContentsMargins(0, 0, 0, 0)
        engine_label, model_label = QLabel("Engine:"), QLabel("Model:")
        w1 = max(engine_label.sizeHint().width(), model_label.sizeHint().width())
        engine_label.setFixedWidth(w1)
        model_label.setFixedWidth(w1)

        config_label, device_label = QLabel("Configuration:"), QLabel("Device:")
        w2 = max(config_label.sizeHint().width(), device_label.sizeHint().width())
        config_label.setFixedWidth(w2)
        device_label.setFixedWidth(w2)

        ocr_layout.addWidget(engine_label)
        ocr_layout.addWidget(self.ocr_engine_combo)
        ocr_layout.addWidget(config_label)
        ocr_layout.addWidget(self.ocr_config_combo)
        ocr_layout.addWidget(QLabel("Hint:"))
        ocr_layout.addWidget(self.ocr_hint_input)

        self.vlm_controls = QWidget()
        vlm_layout = QHBoxLayout(self.vlm_controls)
        vlm_layout.setContentsMargins(0, 0, 0, 0)
        vlm_layout.addWidget(model_label)
        vlm_layout.addWidget(self.vlm_model_combo)
        vlm_layout.addWidget(device_label)
        vlm_layout.addWidget(self.vlm_device_combo)
        vlm_layout.addStretch()

        ocr_grid.addWidget(self.ocr_mode_radio, 0, 0)
        ocr_grid.addWidget(self.ocr_controls, 0, 1, 1, 2)
        ocr_grid.addWidget(self.vlm_mode_radio, 1, 0)
        ocr_grid.addWidget(self.vlm_controls, 1, 1, 1, 2)
        ocr_grid.addWidget(self.extract_pictures_checkbox, 2, 0, 1, 2)
        ocr_grid.addWidget(self.ocr_start_button, 2, 2, alignment=Qt.AlignmentFlag.AlignRight)
        # Translation GroupBox layout
        toolbar_groupbox_translation = QGroupBox("Translation")
        toolbar_groupbox_translation.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
        trans_grid = QGridLayout(toolbar_groupbox_translation)
        trans_grid.setContentsMargins(8, 0, 8, 8)
        trans_grid.setVerticalSpacing(3)
        trans_grid.setHorizontalSpacing(trans_grid.horizontalSpacing() + 2 if trans_grid.horizontalSpacing() >= 0 else 8)
        self.translation_provider_label = QLabel("Provider:")
        provider_cell = QHBoxLayout()
        provider_cell.setContentsMargins(0, 0, 0, 0)
        provider_cell.setSpacing(8)
        provider_cell.addWidget(self.translation_provider_label)
        provider_cell.addWidget(self.translation_url_edit, 1)
        model_cell = QHBoxLayout()
        model_cell.setContentsMargins(0, 0, 0, 0)
        model_cell.setSpacing(4)
        model_cell.addWidget(QLabel("Model:"))
        model_cell.addWidget(self.translation_model_combo, 1)
        model_cell.addWidget(self.translation_refresh_button)
        prompt_label = QLabel("Prompt:")
        prompt_label.setFixedWidth(self.translation_provider_label.sizeHint().width())
        prompt_cell = QHBoxLayout()
        prompt_cell.setContentsMargins(0, 0, 0, 0)
        prompt_cell.setSpacing(8)
        prompt_cell.addWidget(prompt_label)
        prompt_cell.addWidget(self.translation_prompt_button, 1)
        trans_grid.addWidget(QLabel("From:"), 0, 0)
        trans_grid.addWidget(self.translation_source_edit, 0, 1)
        trans_grid.addLayout(provider_cell, 0, 2)
        trans_grid.addLayout(model_cell, 0, 3)
        trans_grid.addWidget(QLabel("To:"), 1, 0)
        trans_grid.addWidget(self.translation_target_edit, 1, 1)
        trans_grid.addLayout(prompt_cell, 1, 2, 1, 2)
        trans_grid.addWidget(self.translation_disable_thinking_checkbox, 2, 0, 1, 2)
        trans_grid.addWidget(self.translation_start_button, 2, 2, 1, 2, alignment=Qt.AlignmentFlag.AlignRight)
        # Views GroupBox layout
        toolbar_groupbox_views = QGroupBox("Views")
        views_layout = QHBoxLayout(toolbar_groupbox_views)
        views_layout.addWidget(self.view_button_1)
        views_layout.addWidget(self.view_button_2)
        views_layout.addWidget(self.view_button_3)
        views_layout.addWidget(self.view_synced_scrolling)
        toolbar = self.addToolBar("Main Toolbar")
        toolbar.layout().setSpacing(4)
        toolbar.addWidget(toolbar_groupbox_ocr)
        toolbar.addWidget(toolbar_groupbox_translation)
        toolbar.addWidget(toolbar_groupbox_views)

    def about_triggered(self):
        QMessageBox.information(
            self,
            "Action",
            "Made by: KNR Stephan - MA8N8W\nPalotai Péter - CVIZYT\nPowered by: Python and PyQt6\n2026\n\nContains AI Generated Code",
        )