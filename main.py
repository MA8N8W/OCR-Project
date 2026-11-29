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
    #OcrEngine,
    OcrOptions,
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
from PyQt6.QtCore import QCoreApplication, QSettings, Qt, QThread, pyqtSignal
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
    QMainWindow,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QSplitter,
    QStatusBar,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from viewers import BaseViewer, InputViewer, MDViewer
from translation import (
    PackageDialog, PackageRegistry, find_route, reachable_routes, translate_document,
)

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
    ):
        super().__init__()
        self.input_path = input_path
        self.output_path = output_path
        self.selected_engine = selected_engine
        self.selected_config = selected_config
        self.vlm_mode = vlm_mode
        self.extract_pictures = extract_pictures
        #self.selected_lang = selected_lang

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
            ocr_opts = TesseractCliOcrOptions(force_full_page_ocr=True)
            device = AcceleratorDevice.CPU

        elif self.selected_engine == "EasyOCR":
            use_cuda = self.selected_config == "cuda"
            ocr_opts = EasyOcrOptions(
                force_full_page_ocr=True,
                use_gpu=use_cuda,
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

class TranslationWorker(QThread):
    completed = pyqtSignal(bool, str)

    def __init__(self, source_path: Path, output_path: Path, route):
        super().__init__()
        self.source_path = source_path
        self.output_path = output_path
        self.route = route

    def run(self):
        try:
            document = DoclingDocument.load_from_json(self.source_path)
            translate_document(document, self.route).save_as_json(self.output_path)
        except Exception as error:
            try:
                self.output_path.unlink(missing_ok=True)
            except OSError as cleanup_error:
                self.completed.emit(False, f"{error}; cleanup failed: {cleanup_error}")
            else:
                self.completed.emit(False, str(error))
        else:
            self.completed.emit(True, str(self.output_path))

class VerificationWorker(QThread):
    finished = pyqtSignal(bool,str)

    def __init__(self):
        super().__init__()

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        palette = QGuiApplication.palette()
        self.accent_color = palette.color(QPalette.ColorRole.Accent)
        self.fallback_color = palette.color(QPalette.ColorRole.Highlight)
        self.accent_hex = self.accent_color.name()

        self.input_path: str | None = None
        self.ocr_json_path: Path | None = None
        self.translation_json_path: Path | None = None
        self.ocr_running: bool = False
        self.translation_running: bool = False
        self.sync_scroll_enabled = False
        self._ocr_temp_dir = tempfile.TemporaryDirectory(prefix="docling-ocr-")
        self.config = Config()
        self.setWindowTitle("Document Scanning & Translation")
        self.setGeometry(100, 100, 1400, 800)

        self.statusBar().showMessage("Welcome!")

        menu = self.menuBar()


        self.splitter = QSplitter(Qt.Orientation.Horizontal)

        #left_panel_content = QLabel("Left Panel Content Here")
        #right_panel_content = QLabel("Right Panel Content Here")

        #left_panel_layout = QVBoxLayout()
        #right_panel_layout = QVBoxLayout()

        #left_panel = QGroupBox("Document")
        #left_panel.setLayout(left_panel_layout)
        #left_panel.layout().addWidget(left_panel_content)

        #right_panel = QGroupBox("OCR Result")
        #right_panel.setLayout(right_panel_layout)
        #right_panel.layout().addWidget(right_panel_content)



        #splitter.addWidget(left_panel)
        #splitter.addWidget(right_panel)

        #splitter.setSizes([400, 400])
        self.splitter.setHandleWidth(1)

        self.setCentralWidget(self.splitter)

        button_open = QAction("&Open", self)
        button_open.triggered.connect(self.open_triggered)
        self.open_action = button_open

        button_load_ocr_json = QAction("Load OCR JSON...", self)
        button_load_ocr_json.triggered.connect(self.load_ocr_json_triggered)
        self.load_ocr_json_action = button_load_ocr_json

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
        file_menu.addAction(button_load_ocr_json)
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
        self.ocr_engine_combo.setFixedWidth(90)
        self.ocr_engine_combo.addItems([
            "TesseractCLI",
            "EasyOCR",
            "RapidOCR",
        ])
        self.ocr_engine_combo.currentTextChanged.connect(self.on_engine_changed)

        self.ocr_config_combo = QComboBox()
        self.ocr_config_combo.setFixedWidth(90)
        self.ocr_config_combo.setDisabled(True)

        self.ocr_hint_combo = QComboBox()
        self.ocr_hint_combo.setFixedWidth(90)
        self.ocr_hint_combo.setDisabled(True)

        self.ocr_mode_radio = QRadioButton("OCR")
        self.vlm_mode_radio = QRadioButton("VLM")
        self.ocr_mode_radio.setChecked(True)
        self.vlm_model_combo = QComboBox()
        self.vlm_model_combo.addItem("GraniteDocling", "granite_docling")
        self.vlm_model_combo.addItem("SmolDocling", "smoldocling")
        self.vlm_device_combo = QComboBox()
        self.vlm_device_combo.addItems(["Auto", "CPU", "CUDA"])
        self.extract_pictures_checkbox = QCheckBox("Extract Images")
        self.extract_pictures_checkbox.setToolTip(
            "Preserve detected picture regions for export. Not all pictures may be detected."
        )

        self.ocr_start_button = QPushButton("Start")
        self.ocr_start_button.clicked.connect(self.start_ocr_clicked)
        self.ocr_start_button.setDisabled(True)
        
        self.translation_source_combo = QComboBox()
        self.translation_target_combo = QComboBox()
        self.translation_indirect_checkbox = QCheckBox("Allow indirect")
        self.translation_start_button = QPushButton("Start")
        self.translation_start_button.clicked.connect(self.start_translation_clicked)
        self.manage_packages_button = QPushButton("Manage Packages")
        self.manage_packages_button.clicked.connect(self.manage_packages_clicked)
        self.translation_source_combo.currentIndexChanged.connect(self._refresh_translation_languages)
        self.translation_target_combo.currentIndexChanged.connect(self._update_translation_controls)
        self.translation_indirect_checkbox.toggled.connect(self._refresh_translation_languages)

        self.view_button_1 = QPushButton("1")
        self.view_button_1.setFixedWidth(25)
        self.view_button_2 = QPushButton("2")
        self.view_button_2.setFixedWidth(25)
        self.view_button_3 = QPushButton("3")
        self.view_button_3.setFixedWidth(25)
        self.view_button_4 = QPushButton("4")
        self.view_button_4.setFixedWidth(25)
        self.view_button_1.setCheckable(True)
        self.view_button_1.setChecked(True)
        self.view_button_2.setCheckable(True)
        self.view_button_3.setCheckable(True)
        self.view_button_4.setCheckable(True)
        self.view_synced_scrolling = QPushButton("Synced Scrolling")
        self.view_synced_scrolling.setCheckable(True)
        self.view_synced_scrolling.setChecked(False)
        self.view_synced_scrolling.toggled.connect(self._toggle_sync_scroll)

        self.input_viewer = InputViewer()
        self.ocr_viewer = MDViewer("ocr", "2. OCR Output")
        self.translation_viewer = MDViewer("mt", "3. Initial Translation")
        self.verification_viewer = MDViewer("llm", "4. LLM Verified Translation")
        self.viewers: dict[str, BaseViewer] = {
            "input": self.input_viewer,
            "ocr": self.ocr_viewer,
            "mt": self.translation_viewer,
            "llm": self.verification_viewer,
        }
        self.view_toggle_buttons: dict[str, QPushButton] = {
            "input": self.view_button_1,
            "ocr": self.view_button_2,
            "mt": self.view_button_3,
            "llm": self.view_button_4,
        }
        self.md_viewers: list[MDViewer] = [
            self.ocr_viewer,
            self.translation_viewer,
            self.verification_viewer,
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
        ocr_layout.addWidget(QLabel("Engine:"))
        ocr_layout.addWidget(self.ocr_engine_combo)
        ocr_layout.addWidget(QLabel("Configuration:"))
        ocr_layout.addWidget(self.ocr_config_combo)
        ocr_layout.addWidget(QLabel("Hint:"))
        ocr_layout.addWidget(self.ocr_hint_combo)
        self.vlm_controls = QWidget()
        vlm_layout = QHBoxLayout(self.vlm_controls)
        vlm_layout.setContentsMargins(0, 0, 0, 0)
        vlm_layout.addWidget(QLabel("Model:"))
        vlm_layout.addWidget(self.vlm_model_combo)
        vlm_layout.addWidget(QLabel("Device:"))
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
        toolbar_groupbox_translation.layout().addWidget(QLabel("From:"), 0, 0)
        toolbar_groupbox_translation.layout().addWidget(self.translation_source_combo, 0, 1)
        toolbar_groupbox_translation.layout().addWidget(QLabel("To:"), 1, 0)
        toolbar_groupbox_translation.layout().addWidget(self.translation_target_combo, 1, 1)
        toolbar_groupbox_translation.layout().addWidget(self.translation_indirect_checkbox, 2, 0, 1, 2)
        toolbar_groupbox_translation.layout().addWidget(self.manage_packages_button, 0, 2)
        toolbar_groupbox_translation.layout().addWidget(self.translation_start_button, 1, 2)

        toolbar_groupbox_views = QGroupBox("Views")
        toolbar_groupbox_views.setLayout(QHBoxLayout())
        #toolbar_groupbox_views.layout().setContentsMargins(8, 0, 8, 8)
        #toolbar_groupbox_views.layout().setVerticalSpacing(1)
        toolbar_groupbox_views.layout().addWidget(self.view_button_1)
        toolbar_groupbox_views.layout().addWidget(self.view_button_2)
        toolbar_groupbox_views.layout().addWidget(self.view_button_3)
        toolbar_groupbox_views.layout().addWidget(self.view_button_4)
        toolbar_groupbox_views.layout().addWidget(self.view_synced_scrolling)



        toolbar = self.addToolBar("Main Toolbar")
        #toolbar.layout().setContentsMargins(10, 5, 10, 5)  # Left, Top, Right, Bottom padding (in pixels)
        toolbar.layout().setSpacing(4)   
        #toolbar.addWidget(QLabel("OCR engine: "))
        toolbar.addWidget(toolbar_groupbox_ocr)
        toolbar.addWidget(toolbar_groupbox_translation)
        toolbar.addWidget(toolbar_groupbox_views)
        try:
            self.package_registry = PackageRegistry()
            self._refresh_translation_languages()
            if self.package_registry.catalog_error:
                self.statusBar().showMessage(
                    f"Cached package catalog could not be loaded: {self.package_registry.catalog_error}"
                )
        except Exception as error:
            self.package_registry = None
            self.statusBar().showMessage(f"Translation package catalog could not be loaded: {error}")
        self._update_translation_controls()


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
        self._update_translation_controls()
        self.open_action.setEnabled(False)
        self.load_ocr_json_action.setEnabled(False)

        self.ocr_worker = OCRWorker(
            self.input_path,
            output_path,
            selected_engine,
            (self.vlm_device_combo if vlm_mode else self.ocr_config_combo).currentText().lower(),
            vlm_mode=vlm_mode,
            extract_pictures=self.extract_pictures_checkbox.isChecked(),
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
            and not self.translation_running
        )

    def _update_ocr_controls(self):
        vlm_mode = self.vlm_mode_radio.isChecked()
        busy = self.ocr_running or self.translation_running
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

    def load_ocr_json_triggered(self):
        json_path, _ = QFileDialog.getOpenFileName(
            self,
            "Load OCR JSON",
            "",
            "Docling JSON (*.json);;All Files (*)",
        )

        if not json_path:
            self.statusBar().showMessage("No OCR JSON loaded")
            return

        try:
            document = self._load_docling_document(json_path)
            markdown, images, warnings = prepare_ocr_preview(document)
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Could not load OCR JSON: {e}")
            self.statusBar().showMessage(f"Could not load OCR JSON: {e}")
            return

        self._clear_output_stages()
        self.ocr_json_path = Path(json_path)
        self._set_markdown_stage_content("ocr", markdown, images)
        self._update_translation_controls()
        self.statusBar().showMessage("OCR JSON loaded: " + json_path)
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
        for stage_id in ("ocr", "mt", "llm"):
            self.md_viewers_by_stage[stage_id].set_content("")
        self._update_translation_controls()

    def _refresh_translation_languages(self):
        try:
            packages = self.package_registry.enabled() if self.package_registry else []
        except Exception as error:
            self.statusBar().showMessage(f"Could not load translation packages: {error}")
            packages = []

        names = {}
        sources = set()
        for pkg in packages:
            if pkg.type != "translate" or not pkg.from_code or not pkg.to_code:
                continue
            names[pkg.from_code] = pkg.from_name or pkg.from_code
            names[pkg.to_code] = pkg.to_name or pkg.to_code
            if pkg.from_code != pkg.to_code:
                sources.add(pkg.from_code)

        def populate(combo, codes, placeholder):
            previous = combo.currentData()
            combo.blockSignals(True)
            combo.clear()
            combo.addItem(placeholder, None)
            for code in sorted(codes, key=lambda value: (names[value].casefold(), value)):
                combo.addItem(f"{names[code]} ({code})", code)
            combo.setCurrentIndex(max(combo.findData(previous), 0))
            combo.blockSignals(False)

        populate(
            self.translation_source_combo, sources,
            "Select language" if sources else "No enabled packages",
        )
        source = self.translation_source_combo.currentData()
        targets = reachable_routes(
            packages, source, self.translation_indirect_checkbox.isChecked()
        ) if source else {}
        populate(
            self.translation_target_combo, targets,
            "Select language" if source else "Select source language",
        )
        self.translation_source_combo.setToolTip(
            "" if sources else "Use Manage Packages to install or enable a translation package."
        )
        self._update_translation_controls()

    def _update_translation_controls(self):
        busy = self.translation_running or self.ocr_running
        self.translation_source_combo.setEnabled(not busy and self.translation_source_combo.count() > 1)
        self.translation_target_combo.setEnabled(not busy and self.translation_target_combo.count() > 1)
        self.translation_indirect_checkbox.setEnabled(not busy)
        self.manage_packages_button.setEnabled(not busy)
        self.translation_start_button.setEnabled(
            not busy and self.ocr_json_path is not None
            and bool(self.translation_source_combo.currentData())
            and bool(self.translation_target_combo.currentData())
        )
        self.save_scanned_action.setEnabled(self.ocr_json_path is not None and not busy)
        self.save_translated_action.setEnabled(self.translation_json_path is not None and not busy)

    def manage_packages_clicked(self):
        try:
            if self.package_registry is None:
                self.package_registry = PackageRegistry()
            dialog = PackageDialog(self.package_registry, self)
            dialog.changed.connect(self._refresh_translation_languages)
            dialog.exec()
            self._refresh_translation_languages()
        except Exception as error:
            QMessageBox.critical(self, "Package manager", str(error))

    def start_translation_clicked(self):
        if self.translation_running or self.ocr_json_path is None:
            return
        source = self.translation_source_combo.currentData()
        target = self.translation_target_combo.currentData()
        if not source or not target or self.package_registry is None:
            QMessageBox.warning(self, "Translation unavailable", "Select source and destination languages.")
            return
        try:
            route = find_route(
                self.package_registry.enabled(), source, target,
                self.translation_indirect_checkbox.isChecked(),
            )
        except Exception as error:
            QMessageBox.warning(self, "Translation unavailable", f"{error}\n\nManage packages to install or enable a route.")
            return
        try:
            with tempfile.NamedTemporaryFile(
                dir=self._ocr_temp_dir.name, prefix="translation-result-", suffix=".json", delete=False
            ) as json_file:
                output_path = Path(json_file.name)
        except OSError as error:
            QMessageBox.critical(self, "Translation failed", f"Could not create an intermediate file: {error}")
            return
        self.translation_running = True
        self._update_translation_controls()
        self._update_ocr_controls()
        self.open_action.setEnabled(False)
        self.load_ocr_json_action.setEnabled(False)
        self.translation_worker = TranslationWorker(self.ocr_json_path, output_path, route)
        self.translation_worker.completed.connect(self.on_translation_complete)
        self.translation_worker.start()
        self.statusBar().showMessage("Translating document...")

    def on_translation_complete(self, success, result):
        self.translation_running = False
        if success:
            try:
                document = self._load_docling_document(result)
                markdown, images, warnings = prepare_ocr_preview(document)
            except Exception as error:
                QMessageBox.critical(self, "Translation failed", f"Could not load translated document: {error}")
                self.statusBar().showMessage(f"Could not load translated document: {error}")
            else:
                self.translation_json_path = Path(result)
                self._set_markdown_stage_content("mt", markdown, images)
                self._show_preview_warnings(warnings)
                self.statusBar().showMessage("Translation completed.")
        else:
            QMessageBox.critical(self, "Translation failed", result)
            self.statusBar().showMessage(f"Translation failed: {result}")
        self.open_action.setEnabled(True)
        self.load_ocr_json_action.setEnabled(True)
        self._update_ocr_controls()
        self._update_translation_controls()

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
                    for path in (self.ocr_json_path, self.translation_json_path)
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
        self.load_ocr_json_action.setEnabled(True)
        self._update_ocr_controls()
        self._update_translation_controls()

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
