import os
import sys
import tempfile
import webbrowser
from copy import deepcopy
from pathlib import Path

#from annotated_types import doc
from docling.datamodel.base_models import ConversionStatus, InputFormat
from docling.datamodel.pipeline_options import (
    AcceleratorDevice,
    AcceleratorOptions,
    EasyOcrOptions,
    PdfPipelineOptions,
    RapidOcrOptions,
    TesseractCliOcrOptions,
    VlmConvertOptions,
    VlmPipelineOptions,
)
from docling.datamodel.vlm_engine_options import TransformersVlmEngineOptions
from docling.document_converter import (
    DocumentConverter,
    ImageFormatOption,
    PdfFormatOption,
)
from docling.pipeline.vlm_pipeline import VlmPipeline
from docling_core.types.doc import DoclingDocument, ImageRefMode, PictureItem
from PIL import ImageQt
from pydantic import AnyUrl
from PyQt6.QtCore import QSettings, Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QAction, QGuiApplication, QIcon, QImage, QPalette
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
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

from llm_translation import (
    DEFAULT_BASE_URL,
    ModelListWorker,
    TranslationWorker,
    build_system_prompt,
    default_prompt_placeholder,
)
from viewers import BaseViewer, InputViewer, MDViewer


def get_app_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def prepare_ocr_preview(document: DoclingDocument) -> tuple[str, dict[str, QImage], list[str]]:
    preview = deepcopy(document)
    images: dict[str, QImage] = {}
    warnings = []
    for index, picture in enumerate(preview.pictures, start=1):
        image_ref = picture.image
        if image_ref is None:
            continue
        if not isinstance(image_ref.uri, AnyUrl) or image_ref.uri.scheme != "data":
            warnings.append(f"Picture {index} is not embedded in the document.")
            picture.image = None
            continue
        try:
            image = image_ref.pil_image
            if image is None:
                raise ValueError("the image data is unavailable")
            qt_image = ImageQt.toqimage(image).copy()
            if qt_image.isNull():
                raise ValueError("the image could not be decoded")
        except (OSError, ValueError, IndexError) as error:
            warnings.append(f"Picture {index} could not be displayed: {error}")
            picture.image = None
            continue
        url = f"ocr-preview://document/picture-{index}"
        images[url] = qt_image
        image_ref.uri = AnyUrl(url)

    markdown = preview.export_to_markdown(image_mode=ImageRefMode.REFERENCED)
    return markdown, images, warnings


class Config:
    def __init__(self):
        self.app_root = get_app_root()
        self.ini_path = self.app_root / "config.ini"
        self.settings = QSettings(str(self.ini_path), QSettings.Format.IniFormat)

    def has_config_file(self) -> bool:
        return self.ini_path.is_file()

class OCRWorker(QThread):
    completed = pyqtSignal(bool, str)

    def __init__(
        self, input_path: str, output_path: str, selected_engine: str,
        selected_config: str, vlm_mode: bool = False, extract_pictures: bool = False,
        selected_lang: str = "",
    ):
        super().__init__()
        self.input_path = input_path
        self.output_path = output_path
        self.selected_engine = selected_engine
        self.selected_config = selected_config
        self.vlm_mode = vlm_mode
        self.extract_pictures = extract_pictures
        self.selected_lang = selected_lang

    def run(self):
        try:
            if self.vlm_mode:
                self._run_vlm()
            else:
                self._run_ocr()
        except Exception as e:
            output_path = Path(self.output_path)
            try:
                if output_path.exists():
                    output_path.unlink()
            except OSError as cleanup_error:
                self.completed.emit(
                    False,
                    f"{e}; failed to remove incomplete OCR JSON: {cleanup_error}",
                )
            else:
                self.completed.emit(False, str(e))

    def _run_vlm(self):
        devices = {
            "auto": AcceleratorDevice.AUTO,
            "cpu": AcceleratorDevice.CPU,
            "cuda": AcceleratorDevice.CUDA,
        }
        if self.selected_config not in devices:
            raise ValueError(f"Unsupported VLM device: {self.selected_config}")
        if self.selected_config == "cuda":
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA was selected, but PyTorch cannot access a CUDA device.")

        device = devices[self.selected_config]
        options = VlmPipelineOptions(
            vlm_options=VlmConvertOptions.from_preset(
                self.selected_engine,
                engine_options=TransformersVlmEngineOptions(),
            ),
            accelerator_options=AcceleratorOptions(num_threads=4, device=device),
            generate_picture_images=self.extract_pictures,
        )
        self._convert(options)

    def _run_ocr(self):
        pipeline_options = PdfPipelineOptions()
        pipeline_options.do_ocr = True

        if self.selected_engine == "TesseractCLI":
            ocr_opts = TesseractCliOcrOptions(
                force_full_page_ocr=True,
                lang=[self.selected_lang or "eng"],
            )
            device = AcceleratorDevice.CPU

        elif self.selected_engine == "EasyOCR":
            use_cuda = self.selected_config == "cuda"
            ocr_opts = EasyOcrOptions(
                force_full_page_ocr=True,
                use_gpu=use_cuda,
                lang=[self.selected_lang or "en"],
            )
            device = AcceleratorDevice.CUDA if use_cuda else AcceleratorDevice.CPU

        elif self.selected_engine == "RapidOCR":
            rapid_params = {}
            if self.selected_config == "openvino":
                rapid_params["EngineConfig.openvino.inference_num_threads"] = 4
                device = AcceleratorDevice.CPU
            elif self.selected_config == "torch":
                device = AcceleratorDevice.CUDA
            else:
                device = AcceleratorDevice.CPU

            ocr_opts = RapidOcrOptions(
                force_full_page_ocr=True,
                backend=self.selected_config,
                rapidocr_params=rapid_params,
                lang=[self.selected_lang or "en"],
            )

        else:
            raise ValueError(f"Unsupported OCR engine: {self.selected_engine}")

        pipeline_options.ocr_options = ocr_opts
        pipeline_options.accelerator_options = AcceleratorOptions(
            num_threads=4,
            device=device,
        )
        pipeline_options.generate_picture_images = self.extract_pictures
        self._convert(pipeline_options)

    def _convert(self, options: PdfPipelineOptions | VlmPipelineOptions):
        if isinstance(options, VlmPipelineOptions):
            pdf_options = PdfFormatOption(pipeline_cls=VlmPipeline, pipeline_options=options)
            image_options = ImageFormatOption(pipeline_cls=VlmPipeline, pipeline_options=options)
        else:
            pdf_options = PdfFormatOption(pipeline_options=options)
            image_options = ImageFormatOption(pipeline_options=options)
        converter = DocumentConverter(
            allowed_formats=[InputFormat.PDF, InputFormat.IMAGE],
            format_options={
                InputFormat.PDF: pdf_options,
                InputFormat.IMAGE: image_options,
            },
        )
        result = converter.convert(self.input_path)
        if result.status != ConversionStatus.SUCCESS:
            details = "; ".join(error.error_message for error in result.errors)
            raise RuntimeError(
                f"Conversion status: {result.status.value}"
                + (f". {details}" if details else "")
            )
        result.document.save_as_json(self.output_path)
        self.completed.emit(True, self.output_path)

class PromptDropdown(QComboBox):
    """Looks like a dropdown, but opens the prompt drawer instead of a list."""

    popup_requested = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.addItem("")

    def showPopup(self):
        self.popup_requested.emit()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        palette = QGuiApplication.palette()
        self.accent_color = palette.color(QPalette.ColorRole.Accent)
        self.fallback_color = palette.color(QPalette.ColorRole.Highlight)
        self.accent_hex = self.accent_color.name()

        self.input_path: str | None = None
        self.ocr_json_path: Path | None = None
        self.ocr_running: bool = False
        self.sync_scroll_enabled = False
        self._ocr_temp_dir = tempfile.TemporaryDirectory(prefix="docling-ocr-")
        self.config = Config()
        self.setWindowTitle("Document Scanning & Translation")
        self.setGeometry(100, 100, 1400, 800)

        self.statusBar().showMessage("Welcome!")

        menu = self.menuBar()

        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setHandleWidth(1)

        self.setCentralWidget(self.splitter)

        button_open = QAction("&Open", self)
        button_open.triggered.connect(self.open_triggered)
        self.open_action = button_open

        button_load_json = QAction("Load JSON...", self)
        button_load_json.triggered.connect(self.load_json_triggered)
        self.load_json_action = button_load_json

        self.save_scanned_action = QAction("Save Scanned", self)
        self.save_scanned_action.triggered.connect(lambda: self.save_triggered("ocr"))
        self.save_translated_action = QAction("Save Translated", self)
        self.save_translated_action.triggered.connect(lambda: self.save_triggered("mt"))
        self.save_scanned_action.setEnabled(False)
        self.save_translated_action.setEnabled(False)

        button_exit = QAction("&Exit", self)
        button_exit.triggered.connect(QApplication.instance().quit)

        button_home = QAction("&Home", self)
        button_home.triggered.connect(self.home_triggered)

        button_issues = QAction("&Issues", self)
        button_issues.triggered.connect(self.issues_triggered)

        button_about = QAction("&About", self)
        button_about.triggered.connect(self.about_triggered)

        file_menu = menu.addMenu("&File")
        file_menu.addAction(button_open)
        file_menu.addAction(button_load_json)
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

        self.ocr_engine_combo = QComboBox()
        self.ocr_engine_combo.setFixedWidth(100)
        self.ocr_engine_combo.addItems([
            "TesseractCLI",
            "EasyOCR",
            "RapidOCR",
        ])
        self.ocr_engine_combo.currentTextChanged.connect(self.on_engine_changed)

        self.ocr_config_combo = QComboBox()
        self.ocr_config_combo.setFixedWidth(100)
        self.ocr_config_combo.setDisabled(True)

        self.ocr_hint_input = QLineEdit()
        self.ocr_hint_input.setFixedWidth(100)
        self.ocr_hint_input.setToolTip(
            "OCR language code, such as eng for TesseractCLI or en for EasyOCR and RapidOCR."
        )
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
        self.extract_pictures_checkbox.setToolTip(
            "Preserve detected picture regions for export. Not all pictures may be detected."
        )

        self.ocr_start_button = QPushButton("Start")
        self.ocr_start_button.clicked.connect(self.start_ocr_clicked)
        self.ocr_start_button.setDisabled(True)
        
        self.translation_json_path: Path | None = None
        self.translation_running = False
        self.translation_cancel_reason: str | None = None
        self.health_worker = None
        self.translation_health_timer = QTimer(self)
        self.translation_health_timer.setInterval(5000)
        self.translation_health_timer.timeout.connect(self._check_translation_provider)
        self.model_list_worker = None
        self.translation_worker = None
        self.translation_url_edit = QLineEdit(DEFAULT_BASE_URL)
        self.translation_url_edit.setToolTip("Base URL of an OpenAI compatible provider (e.g. Ollama)")
        self.translation_url_edit.editingFinished.connect(self._refresh_translation_models)
        self.translation_model_combo = QComboBox()
        self.translation_model_combo.setFixedWidth(150)
        self.translation_refresh_button = QPushButton("⟳")
        self.translation_refresh_button.setFixedWidth(28)
        self.translation_refresh_button.setToolTip("Refresh the model list")
        self.translation_refresh_button.clicked.connect(self._refresh_translation_models)
        self.translation_source_edit = QLineEdit()
        self.translation_source_edit.setPlaceholderText("Optional")
        self.translation_target_edit = QLineEdit()
        self.translation_target_edit.setPlaceholderText("e.g. English")
        self.translation_start_button = QPushButton("Start")
        self.translation_start_button.clicked.connect(self.start_translation_clicked)
        self.translation_prompt_edit = QPlainTextEdit()
        self.translation_prompt_edit.setPlaceholderText(default_prompt_placeholder())
        self.translation_prompt_edit.textChanged.connect(self._update_prompt_button)
        # Drawer: a popup under the toolbar, so opening it never resizes the toolbar.
        self.translation_prompt_drawer = QFrame(self, Qt.WindowType.Popup)
        self.translation_prompt_drawer.setFrameShape(QFrame.Shape.StyledPanel)
        drawer_layout = QVBoxLayout(self.translation_prompt_drawer)
        drawer_layout.setContentsMargins(4, 4, 4, 4)
        drawer_layout.addWidget(QLabel("System prompt override (leave empty to use the default):"))
        drawer_layout.addWidget(self.translation_prompt_edit)
        self.translation_prompt_button = PromptDropdown()
        self.translation_prompt_button.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.translation_prompt_button.setMinimumContentsLength(10)
        self.translation_prompt_button.setMinimumWidth(200)
        self.translation_prompt_button.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        self.translation_prompt_button.setToolTip("Click to edit the system prompt")
        self.translation_prompt_button.popup_requested.connect(self._open_prompt_drawer)
        self._update_prompt_button()

        self.view_button_1 = QPushButton("1")
        self.view_button_1.setFixedWidth(25)
        self.view_button_2 = QPushButton("2")
        self.view_button_2.setFixedWidth(25)
        self.view_button_3 = QPushButton("3")
        self.view_button_3.setFixedWidth(25)
        self.view_button_1.setCheckable(True)
        self.view_button_1.setChecked(True)
        self.view_button_2.setCheckable(True)
        self.view_button_3.setCheckable(True)
        self.view_synced_scrolling = QPushButton("Synced Scrolling")
        self.view_synced_scrolling.setCheckable(True)
        self.view_synced_scrolling.setChecked(False)
        self.view_synced_scrolling.toggled.connect(self._toggle_sync_scroll)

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
        self.md_viewers: list[MDViewer] = [
            self.ocr_viewer,
            self.translation_viewer,
        ]
        self.md_viewers_by_stage: dict[str, MDViewer] = {
            viewer.stage_id: viewer for viewer in self.md_viewers
        }

        for stage_id, viewer in self.viewers.items():
            self.splitter.addWidget(viewer)
            viewer.closed_requested.connect(self._sync_view_toggle)
            self.view_toggle_buttons[stage_id].toggled.connect(viewer.setVisible)
            viewer.setVisible(self.view_toggle_buttons[stage_id].isChecked())
        self.splitter.setSizes([500, 300, 300, 300])

        for markdown_viewer in self.md_viewers:
            markdown_viewer.scroll_block_changed.connect(self._on_md_scrolled)

        toolbar_groupbox_ocr = QGroupBox("Optical Character Recognition")
        toolbar_groupbox_ocr.setLayout(QGridLayout())
        toolbar_groupbox_ocr.layout().setContentsMargins(8, 0, 8, 8)
        toolbar_groupbox_ocr.layout().setVerticalSpacing(1)
        self.ocr_controls = QWidget()
        ocr_layout = QHBoxLayout(self.ocr_controls)
        ocr_layout.setContentsMargins(0, 0, 0, 0)
        engine_label = QLabel("Engine:")
        model_label = QLabel("Model:")
        first_label_width = max(
            engine_label.sizeHint().width(),
            model_label.sizeHint().width(),
        )
        engine_label.setFixedWidth(first_label_width)
        model_label.setFixedWidth(first_label_width)
        configuration_label = QLabel("Configuration:")
        device_label = QLabel("Device:")
        second_label_width = max(
            configuration_label.sizeHint().width(),
            device_label.sizeHint().width(),
        )
        configuration_label.setFixedWidth(second_label_width)
        device_label.setFixedWidth(second_label_width)
        ocr_layout.addWidget(engine_label)
        ocr_layout.addWidget(self.ocr_engine_combo)
        ocr_layout.addWidget(configuration_label)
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
        toolbar_groupbox_ocr.layout().addWidget(self.ocr_mode_radio, 0, 0)
        toolbar_groupbox_ocr.layout().addWidget(self.ocr_controls, 0, 1, 1, 2)
        toolbar_groupbox_ocr.layout().addWidget(self.vlm_mode_radio, 1, 0)
        toolbar_groupbox_ocr.layout().addWidget(self.vlm_controls, 1, 1, 1, 2)
        toolbar_groupbox_ocr.layout().addWidget(self.extract_pictures_checkbox, 2, 0, 1, 2)
        toolbar_groupbox_ocr.layout().addWidget(
            self.ocr_start_button, 2, 2, alignment=Qt.AlignmentFlag.AlignRight
        )
        self.ocr_mode_radio.toggled.connect(self._update_ocr_controls)
        self.vlm_model_combo.currentIndexChanged.connect(self._update_ocr_button_state)
        self._update_ocr_controls()

        toolbar_groupbox_translation = QGroupBox("Translation")
        toolbar_groupbox_translation.setLayout(QGridLayout())
        toolbar_groupbox_translation.layout().setContentsMargins(8, 0, 8, 8)
        toolbar_groupbox_translation.layout().setVerticalSpacing(1)
        layout = toolbar_groupbox_translation.layout()
        self.translation_provider_label = QLabel("Provider:")
        model_cell = QHBoxLayout()
        model_cell.setContentsMargins(0, 0, 0, 0)
        model_cell.setSpacing(4)
        model_cell.addWidget(QLabel("Model:"))
        model_cell.addWidget(self.translation_model_combo, 1)
        model_cell.addWidget(self.translation_refresh_button)
        provider_cell = QHBoxLayout()
        provider_cell.setContentsMargins(0, 0, 0, 0)
        provider_cell.setSpacing(8)
        provider_cell.addWidget(self.translation_provider_label)
        provider_cell.addWidget(self.translation_url_edit, 1)
        prompt_label = QLabel("Prompt:")
        prompt_label.setFixedWidth(self.translation_provider_label.sizeHint().width())
        prompt_cell = QHBoxLayout()
        prompt_cell.setContentsMargins(0, 0, 0, 0)
        prompt_cell.setSpacing(8)
        prompt_cell.addWidget(prompt_label)
        prompt_cell.addWidget(self.translation_prompt_button, 1)
        prompt_cell.addWidget(self.translation_start_button)
        layout.addWidget(QLabel("From:"), 0, 0)
        layout.addWidget(self.translation_source_edit, 0, 1)
        layout.addLayout(provider_cell, 0, 2)
        layout.addLayout(model_cell, 0, 3)
        layout.addWidget(QLabel("To:"), 1, 0)
        layout.addWidget(self.translation_target_edit, 1, 1)
        layout.addLayout(prompt_cell, 1, 2, 1, 2)
        toolbar_groupbox_translation.setSizePolicy(
            QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred
        )
        self.translation_source_edit.setFixedWidth(100)
        self.translation_target_edit.setFixedWidth(100)
        self.translation_url_edit.setFixedWidth(150)

        toolbar_groupbox_views = QGroupBox("Views")
        toolbar_groupbox_views.setLayout(QHBoxLayout())
        toolbar_groupbox_views.layout().addWidget(self.view_button_1)
        toolbar_groupbox_views.layout().addWidget(self.view_button_2)
        toolbar_groupbox_views.layout().addWidget(self.view_button_3)
        toolbar_groupbox_views.layout().addWidget(self.view_synced_scrolling)

        toolbar = self.addToolBar("Main Toolbar")
        toolbar.layout().setSpacing(4)
        toolbar.addWidget(toolbar_groupbox_ocr)
        toolbar.addWidget(toolbar_groupbox_translation)
        toolbar.addWidget(toolbar_groupbox_views)
        self._refresh_translation_models()

    def _update_prompt_button(self):
        text = " ".join(self.translation_prompt_edit.toPlainText().split())
        self.translation_prompt_button.setItemText(0, text or "System Default")

    def _open_prompt_drawer(self):
        button = self.translation_prompt_button
        group = button.parentWidget()
        width = max(group.width(), 420) if group else 420
        top_left = group.mapToGlobal(group.rect().bottomLeft()) if group else button.mapToGlobal(button.rect().bottomLeft())
        self.translation_prompt_drawer.setGeometry(top_left.x(), top_left.y(), width, 140)
        self.translation_prompt_drawer.show()
        self.translation_prompt_edit.setFocus()

    def _refresh_translation_models(self):
        if self.model_list_worker is not None and self.model_list_worker.isRunning():
            return
        self.translation_refresh_button.setEnabled(False)
        self.model_list_worker = ModelListWorker(self.translation_url_edit.text().strip(), "")
        self.model_list_worker.completed.connect(self._on_models_listed)
        self.model_list_worker.start()

    def _on_models_listed(self, success, result):
        self.translation_refresh_button.setEnabled(True)
        previous = self.translation_model_combo.currentText()
        self.translation_model_combo.clear()
        if success:
            self.translation_model_combo.addItems(result)
            if previous in result:
                self.translation_model_combo.setCurrentText(previous)
            self.statusBar().showMessage(f"{len(result)} model(s) available")
        else:
            self.statusBar().showMessage(f"Could not list models: {result}")

    def start_translation_clicked(self):
        if self.translation_running:
            self.stop_translation()
            return
        if self.ocr_json_path is None:
            QMessageBox.warning(self, "Translation", "Run OCR or load a JSON document first.")
            return
        model = self.translation_model_combo.currentText().strip()
        if not model:
            QMessageBox.warning(
                self, "Translation", "No model selected. Check the provider URL and press Refresh."
            )
            return
        target = self.translation_target_edit.text().strip()
        if not target:
            answer = QMessageBox.warning(
                self, "Destination language",
                "The destination language is empty. Continue anyway?",
                QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if answer != QMessageBox.StandardButton.Ok:
                return
        prompt = build_system_prompt(
            self.translation_source_edit.text(), target, self.translation_prompt_edit.toPlainText()
        )
        output_path = Path(self._ocr_temp_dir.name) / "translation.json"
        self.translation_running = True
        self.translation_cancel_reason = None
        self.translation_start_button.setText("Stop")
        self.statusBar().showMessage("Translating...")
        self.translation_worker = TranslationWorker(
            self.ocr_json_path, output_path, self.translation_url_edit.text().strip(),
            "", model, prompt,
        )
        self.translation_worker.completed.connect(self.on_translation_complete)
        self.translation_worker.start()
        self.translation_health_timer.start()

    def stop_translation(self, reason: str | None = None):
        if self.translation_worker is not None and self.translation_running:
            self.translation_cancel_reason = reason
            self.translation_start_button.setEnabled(False)
            self.statusBar().showMessage("Stopping translation...")
            self.translation_worker.cancel()

    def _check_translation_provider(self):
        if not self.translation_running or (
            self.health_worker is not None and self.health_worker.isRunning()
        ):
            return
        self.health_worker = ModelListWorker(self.translation_url_edit.text().strip(), "")
        self.health_worker.completed.connect(self._on_provider_checked)
        self.health_worker.start()

    def _on_provider_checked(self, success, result):
        if not success and self.translation_running:
            self.stop_translation(f"The model provider is no longer reachable: {result}")

    def on_translation_complete(self, success, result):
        self.translation_running = False
        self.translation_health_timer.stop()
        self.translation_start_button.setText("Start")
        self.translation_start_button.setEnabled(True)
        if not success and self.translation_cancel_reason is None and result == "Translation cancelled.":
            self.statusBar().showMessage(result)
            return
        if not success and self.translation_cancel_reason:
            result = self.translation_cancel_reason
        if success:
            try:
                document = self._load_docling_document(result)
                markdown, images, warnings = prepare_ocr_preview(document)
            except Exception as e:
                success, result = False, f"Translation result could not be loaded: {e}"
            else:
                self.translation_json_path = Path(result)
                self._set_markdown_stage_content("mt", markdown, images)
                self.statusBar().showMessage("Translation completed.")
                self._show_preview_warnings(warnings)
                return
        QMessageBox.critical(self, "Error", f"Translation failed: {result}")
        self.statusBar().showMessage(f"Translation failed: {result}")


    def start_ocr_clicked(self):
        vlm_mode = self.vlm_mode_radio.isChecked()
        selected_engine = (
            self.vlm_model_combo.currentData()
            if vlm_mode else self.ocr_engine_combo.currentText()
        )
        if not self.input_path or not selected_engine:
            QMessageBox.warning(
                self,
                "OCR unavailable",
                "Select an input file and OCR engine before starting OCR.",
            )
            return

        if self.ocr_running:
            return

        self._clear_output_stages()
        with tempfile.NamedTemporaryFile(
            dir=self._ocr_temp_dir.name,
            prefix="ocr-result-",
            suffix=".json",
            delete=False,
        ) as json_file:
            output_path = json_file.name

        self.ocr_running = True
        self._update_ocr_controls()
        self.open_action.setEnabled(False)
        self.load_json_action.setEnabled(False)

        self.ocr_worker = OCRWorker(
            self.input_path,
            output_path,
            selected_engine,
            (self.vlm_device_combo if vlm_mode else self.ocr_config_combo).currentText().lower(),
            vlm_mode=vlm_mode,
            extract_pictures=self.extract_pictures_checkbox.isChecked(),
            selected_lang=self.ocr_hint_input.text().strip(),
        )
        self.ocr_worker.completed.connect(self.on_ocr_complete)
        self.ocr_worker.start()

    def _update_ocr_button_state(self):
        selected_engine = (
            self.vlm_model_combo.currentData()
            if self.vlm_mode_radio.isChecked() else self.ocr_engine_combo.currentText()
        )
        self.ocr_start_button.setEnabled(
            bool(self.input_path and selected_engine) and not self.ocr_running
        )

    def _update_ocr_controls(self):
        vlm_mode = self.vlm_mode_radio.isChecked()
        busy = self.ocr_running
        self.ocr_mode_radio.setEnabled(not busy)
        self.vlm_mode_radio.setEnabled(not busy)
        self.ocr_controls.setEnabled(not vlm_mode and not busy)
        self.vlm_controls.setEnabled(vlm_mode and not busy)
        self.extract_pictures_checkbox.setEnabled(not busy)
        self._update_ocr_button_state()

    def open_triggered(self):
        input_path, _ = QFileDialog.getOpenFileName(
            self,
            "Open File",
            "",  # Empty string defaults to the current working directory
            "PDF Files (*.pdf);;Image Files (*.bmp *.png *.jpg *.jpeg *.webp *.tiff);;All Files (*)"
        )

        if not input_path:
            print("User cancelled the dialog.") 
            self.statusBar().showMessage("Current document unchanged")
            return

        print(f"Selected file: {input_path}")
        self.statusBar().showMessage("File selected: " + input_path)
        self.input_path = input_path
        self.input_viewer.load_file(input_path)
        self._clear_output_stages()
        self._update_ocr_button_state()

    def load_json_triggered(self):
        json_path, _ = QFileDialog.getOpenFileName(
            self,
            "Load JSON",
            "",
            "Docling JSON (*.json);;All Files (*)",
        )

        if not json_path:
            self.statusBar().showMessage("No JSON loaded")
            return

        try:
            document = self._load_docling_document(json_path)
            markdown, images, warnings = prepare_ocr_preview(document)
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Could not load JSON: {e}")
            self.statusBar().showMessage(f"Could not load JSON: {e}")
            return

        self._clear_output_stages()
        self.ocr_json_path = Path(json_path)
        self._set_markdown_stage_content("ocr", markdown, images)
        self.statusBar().showMessage("OCR loaded: " + json_path)
        self._show_preview_warnings(warnings)

    def _load_docling_document(self, json_path: str | Path):
        result = DocumentConverter(
            allowed_formats=[InputFormat.JSON_DOCLING]
        ).convert(str(json_path))
        return result.document

    def _set_markdown_stage_content(
        self, stage_id: str, markdown: str, images: dict[str, QImage] | None = None,
    ):
        self.md_viewers_by_stage[stage_id].set_content(markdown, images)

    def _show_preview_warnings(self, warnings: list[str]):
        if warnings:
            QMessageBox.warning(
                self, "Preview pictures",
                "Some pictures could not be displayed:\n\n" + "\n".join(warnings),
            )

    def _clear_output_stages(self):
        self.ocr_json_path = None
        self.translation_json_path = None
        for stage_id in ("ocr", "mt"):
            self.md_viewers_by_stage[stage_id].set_content("")

    def _sync_view_toggle(self, stage_id: str):
        button = self.view_toggle_buttons.get(stage_id)
        if button is not None:
            button.setChecked(False)

    def _toggle_sync_scroll(self, checked: bool):
        self.sync_scroll_enabled = checked

    def _on_md_scrolled(self, source_id: str, block_num: int, intra_ratio: float):
        if not self.sync_scroll_enabled:
            return

        source_viewer = self.md_viewers_by_stage.get(source_id)
        if source_viewer is None:
            return

        source_total = source_viewer.browser.document().blockCount()
        for target_viewer in self.md_viewers:
            if target_viewer is not source_viewer and target_viewer.isVisible():
                target_viewer.sync_to_block(block_num, source_total, intra_ratio)

    def _save_with_pictures(self, document, output_path: Path, selected_filter: str):
        pictures = [
            item for item, _ in document.iterate_items()
            if isinstance(item, PictureItem) and item.image is not None
        ]
        if not pictures:
            if "Plain Text" in selected_filter:
                output_path.write_text(document.export_to_text(), encoding="utf-8")
            elif "Markdown" in selected_filter:
                output_path.write_text(document.export_to_markdown(), encoding="utf-8")
            elif "HTML" in selected_filter:
                output_path.write_text(document.export_to_html(), encoding="utf-8")
            elif "JSON Document Structure" in selected_filter:
                document.save_as_json(output_path)
            else:
                raise ValueError(f"Unsupported output format: {selected_filter}")
            return

        for number, picture in enumerate(pictures, start=1):
            if picture.image is None or picture.image.pil_image is None:
                raise ValueError(f"Picture {number} has no accessible image.")

        base_name = output_path.stem + "_artifacts"
        suffix = 1
        while True:
            name = base_name if suffix == 1 else f"{base_name}_{suffix}"
            artifacts_dir = output_path.parent / name
            try:
                artifacts_dir.mkdir()
                break
            except FileExistsError:
                suffix += 1

        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=output_path.parent, prefix=".ocr-export-", delete=False
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)

            if "Markdown" in selected_filter or "HTML" in selected_filter:
                export_document = deepcopy(document)
                for page in export_document.pages.values():
                    page.image = None
                if "Markdown" in selected_filter:
                    export_document.save_as_markdown(
                        temporary_path, artifacts_dir=Path(name),
                        image_mode=ImageRefMode.REFERENCED,
                    )
                else:
                    export_document.save_as_html(
                        temporary_path, artifacts_dir=Path(name),
                        image_mode=ImageRefMode.REFERENCED,
                    )
            else:
                for number, picture in enumerate(pictures, start=1):
                    if picture.image is None:
                        raise ValueError(f"Picture {number} has no image reference.")
                    image = picture.image.pil_image
                    if image is None:
                        raise ValueError(f"Picture {number} has no accessible image.")
                    image.save(artifacts_dir / f"picture_{number:04}.png", format="PNG")
                if "Plain Text" in selected_filter:
                    temporary_path.write_text(document.export_to_text(), encoding="utf-8")
                elif "JSON Document Structure" in selected_filter:
                    document.save_as_json(temporary_path)
                else:
                    raise ValueError(f"Unsupported output format: {selected_filter}")
            temporary_path.replace(output_path)
        except Exception as e:
            raise RuntimeError(
                f"{e}. Partial picture files may remain in {artifacts_dir}."
            ) from e
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()

    def save_triggered(self, stage="ocr"):
        source_path = self.ocr_json_path if stage == "ocr" else self.translation_json_path
        if source_path is None:
            QMessageBox.warning(
                self,
                "No output",
                "Run OCR or translation before saving this output.",
            )
            return

        filters = (
            "Plain Text (*.txt);;"
            "Markdown Document (*.md);;"
            "HTML (*.html);;"
            "JSON Document Structure (*.json)"
        )

        output_path, selected_filter = QFileDialog.getSaveFileName(
            self,
            "Save",
            "",  # Empty string defaults to the current working directory
            filters
        )

        if not output_path:
            print("User cancelled the save dialog.")
            self.statusBar().showMessage("No file saved")
            return
        else:
            if "Plain Text" in selected_filter and not output_path.endswith(".txt"):
                output_path += ".txt"
            elif "Markdown" in selected_filter and not output_path.endswith(".md"):
                output_path += ".md"
            elif "HTML" in selected_filter and not output_path.endswith(".html"):
                output_path += ".html"
            elif "JSON Document Structure" in selected_filter and not output_path.endswith(".json"):
                output_path += ".json"

            if (
                any(
                    path is not None and Path(output_path).resolve() == path.resolve()
                    for path in (self.ocr_json_path)
                )
            ):
                QMessageBox.warning(
                    self,
                    "Source JSON",
                    "Choose a different destination to keep the intermediate documents unchanged.",
                )
                return

            try:
                document = self._load_docling_document(source_path)
                self._save_with_pictures(document, Path(output_path), selected_filter)
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Saving failed: {e}")
                self.statusBar().showMessage(f"Saving failed: {e}")
                return

            print(f"Selected save path: {output_path}")
            self.statusBar().showMessage("File saved: " + output_path)
        
    def home_triggered(self):
        webbrowser.open("https://github.com/MA8N8W/OCR-Project")

    def issues_triggered(self):
        webbrowser.open("https://github.com/MA8N8W/OCR-Project/issues/")

    def about_triggered(self):
        QMessageBox.information(self, "Action", "Made by: KNR Stephan - MA8N8W\nPowered by: Python and PyQt6\n2026\n\nContains AI Generated Code")

    def on_engine_changed(self, ocr_engine_name: str):
        self.ocr_config_combo.clear()
        language_placeholders = {
            "TesseractCLI": "eng",
            "EasyOCR": "en",
            "RapidOCR": "en",
        }
        self.ocr_hint_input.setPlaceholderText(
            language_placeholders.get(ocr_engine_name, "en")
        )
        #if engine_name == "TesseractCLI":
        if ocr_engine_name == "EasyOCR":
            self.ocr_config_combo.addItems([
                "CPU",
                "CUDA",
            ])
        if ocr_engine_name == "RapidOCR":
            self.ocr_config_combo.addItems([
                "Torch",
                "OpenVino",
                "ONNXRuntime",
            ])
        self.ocr_config_combo.setEnabled(self.ocr_config_combo.count() > 1)
        self._update_ocr_button_state()

    def on_ocr_complete(self, success, result):
        self.ocr_running = False
        if success:
            try:
                document = self._load_docling_document(result)
                markdown, images, warnings = prepare_ocr_preview(document)
            except Exception as e:
                self.ocr_json_path = None
                QMessageBox.critical(self, "Error", f"OCR result could not be loaded: {e}")
                self.statusBar().showMessage(f"OCR result could not be loaded: {e}")
            else:
                self.ocr_json_path = Path(result)
                self._set_markdown_stage_content("ocr", markdown, images)
                if warnings:
                    self._show_preview_warnings(warnings)
                    self.statusBar().showMessage("OCR completed; some pictures could not be displayed.")
                else:
                    QMessageBox.information(self, "Success", "OCR processing completed successfully.")
                    self.statusBar().showMessage("OCR processing completed successfully.")
        else:
            self.ocr_json_path = None
            QMessageBox.critical(self, "Error", f"OCR processing failed: {result}")
            self.statusBar().showMessage(f"OCR processing failed: {result}")
        self.open_action.setEnabled(True)
        self.load_json_action.setEnabled(True)
        self._update_ocr_controls()

    def closeEvent(self, event):
        if self.ocr_running or self.translation_running:
            QMessageBox.warning(self, "Processing", "Wait for processing to finish before closing.")
            event.ignore()
            return
        super().closeEvent(event)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setWindowIcon(QIcon(os.path.join(os.path.dirname(__file__), "myicon.ico")))
    icon = QIcon("icon.ico")
    window = MainWindow()
    window.setWindowIcon(icon)
    window.show()
    sys.exit(app.exec())
