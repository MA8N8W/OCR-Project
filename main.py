import sys
import tempfile
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message=".*pin_memory.*")

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    AcceleratorDevice,
    AcceleratorOptions,
    EasyOcrOptions,
    PdfPipelineOptions,
    RapidOcrOptions,
    TesseractCliOcrOptions,
)
from docling.document_converter import DocumentConverter, ImageFormatOption, PdfFormatOption
from PyQt6.QtCore import QSettings, QThread, pyqtSignal
from PyQt6.QtGui import QIcon
from PyQt6.QtWidgets import QApplication, QFileDialog, QMessageBox

from ui import MainWindowUI


def get_app_root() -> Path:
    return Path(sys.executable if getattr(sys, "frozen", False) else __file__).resolve().parent


class OCRWorker(QThread):
    completed = pyqtSignal(bool, str)

    def __init__(self, input_path: str, output_path: str, engine: str, config: str):
        super().__init__()
        self.input_path = input_path
        self.output_path = output_path
        self.engine = engine
        self.config = config

    def run(self):
        try:
            opts = PdfPipelineOptions(do_ocr=True)
            device = AcceleratorDevice.CPU

            if self.engine == "TesseractCLI":
                opts.ocr_options = TesseractCliOcrOptions(force_full_page_ocr=True)
            elif self.engine == "EasyOCR":
                use_cuda = self.config == "cuda"
                opts.ocr_options = EasyOcrOptions(force_full_page_ocr=True, use_gpu=use_cuda)
                if use_cuda:
                    device = AcceleratorDevice.CUDA
            elif self.engine == "RapidOCR":
                params = {"EngineConfig.openvino.inference_num_threads": 4} if self.config == "openvino" else {}
                if self.config == "torch":
                    device = AcceleratorDevice.CUDA
                opts.ocr_options = RapidOcrOptions(
                    force_full_page_ocr=True, backend=self.config, rapidocr_params=params
                )
            else:
                raise ValueError(f"Unsupported OCR engine: {self.engine}")

            opts.accelerator_options = AcceleratorOptions(num_threads=4, device=device)

            converter = DocumentConverter(
                allowed_formats=[InputFormat.PDF, InputFormat.IMAGE],
                format_options={
                    InputFormat.PDF: PdfFormatOption(pipeline_options=opts),
                    InputFormat.IMAGE: ImageFormatOption(pipeline_options=opts),
                },
            )
            converter.convert(self.input_path).document.save_as_json(self.output_path)
            self.completed.emit(True, self.output_path)
        except Exception as e:
            Path(self.output_path).unlink(missing_ok=True)
            self.completed.emit(False, str(e))


class MainWindow(MainWindowUI):
    def __init__(self):
        super().__init__()
        self.input_path: str | None = None
        self.ocr_json_path: Path | None = None
        self.ocr_running = False
        self._temp_dir = tempfile.TemporaryDirectory(prefix="docling-ocr-")
        self.settings = QSettings(str(get_app_root() / "config.ini"), QSettings.Format.IniFormat)

        self._connect_signals()

    def _connect_signals(self):
        self.open_action.triggered.connect(self.open_triggered)
        self.load_json_action.triggered.connect(self.load_ocr_json_triggered)
        self.save_action.triggered.connect(self.save_triggered)
        self.ocr_engine_combo.currentTextChanged.connect(self.on_engine_changed)
        self.ocr_start_button.clicked.connect(self.start_ocr_clicked)

        for v in self.md_viewers.values():
            v.scroll_block_changed.connect(self._on_md_scrolled)

    def _update_ui_state(self):
        busy = self.ocr_running
        self.open_action.setEnabled(not busy)
        self.load_json_action.setEnabled(not busy)
        self.ocr_start_button.setEnabled(bool(self.input_path) and not busy)

    def _clear_outputs(self):
        self.ocr_json_path = None
        for v in self.md_viewers.values():
            v.set_content("")

    def _load_doc(self, json_path: str | Path):
        return DocumentConverter(allowed_formats=[InputFormat.JSON_DOCLING]).convert(str(json_path)).document

    def on_engine_changed(self, engine: str):
        configs = {"EasyOCR": ["CPU", "CUDA"], "RapidOCR": ["Torch", "OpenVino", "ONNXRuntime"]}.get(engine, [])
        self.ocr_config_combo.clear()
        self.ocr_config_combo.addItems(configs)
        self.ocr_config_combo.setEnabled(len(configs) > 1)
        self._update_ui_state()

    def open_triggered(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open File", "", "PDF Files (*.pdf);;Image Files (*.bmp *.png *.jpg *.jpeg *.webp *.tiff);;All Files (*)"
        )
        if not path:
            return self.statusBar().showMessage("Current document unchanged")

        self.input_path = path
        self.input_viewer.load_file(path)
        self._clear_outputs()
        self.save_action.setEnabled(True)
        self._update_ui_state()
        self.statusBar().showMessage(f"File selected: {path}")

    def load_ocr_json_triggered(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load OCR JSON", "", "Docling JSON (*.json);;All Files (*)")
        if not path:
            return
        try:
            md = self._load_doc(path).export_to_markdown()
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Could not load OCR JSON: {e}")
            return

        self._clear_outputs()
        self.ocr_json_path = Path(path)
        self.md_viewers["ocr"].set_content(md)
        self.save_action.setEnabled(True)
        self.statusBar().showMessage(f"OCR JSON loaded: {path}")

    def start_ocr_clicked(self):
        if not self.input_path or self.ocr_running:
            return
        self._clear_outputs()
        with tempfile.NamedTemporaryFile(dir=self._temp_dir.name, suffix=".json", delete=False) as f:
            out_path = f.name

        self.ocr_running = True
        self._update_ui_state()
        self.worker = OCRWorker(
            self.input_path, out_path, self.ocr_engine_combo.currentText(), self.ocr_config_combo.currentText().lower()
        )
        self.worker.completed.connect(self.on_ocr_complete)
        self.worker.start()

    def on_ocr_complete(self, success: bool, result: str):
        self.ocr_running = False
        self._update_ui_state()
        if not success:
            QMessageBox.critical(self, "Error", f"OCR processing failed: {result}")
            self.statusBar().showMessage(f"OCR processing failed: {result}")
            return
        try:
            md = self._load_doc(result).export_to_markdown()
        except Exception as e:
            QMessageBox.critical(self, "Error", f"OCR result could not be loaded: {e}")
            return

        self.ocr_json_path = Path(result)
        self.md_viewers["ocr"].set_content(md)
        QMessageBox.information(self, "Success", "OCR processing completed successfully.")
        self.statusBar().showMessage("OCR processing completed successfully.")

    def save_triggered(self):
        if not self.ocr_json_path:
            QMessageBox.warning(self, "No OCR output", "Run OCR before saving an output file.")
            return

        formats = {
            "Plain Text (*.txt)": (".txt", lambda doc, p: Path(p).write_text(doc.export_to_text(), encoding="utf-8")),
            "Markdown Document (*.md)": (".md", lambda doc, p: Path(p).write_text(doc.export_to_markdown(), encoding="utf-8")),
            "HTML (*.html)": (".html", lambda doc, p: Path(p).write_text(doc.export_to_html(), encoding="utf-8")),
            "JSON Document Structure (*.json)": (".json", lambda doc, p: doc.save_as_json(p)),
        }
        path, selected = QFileDialog.getSaveFileName(self, "Save", "", ";;".join(formats.keys()))
        if not path:
            return

        ext, exporter = formats[selected]
        if not path.endswith(ext):
            path += ext
        if ext == ".json" and Path(path).resolve() == self.ocr_json_path.resolve():
            QMessageBox.warning(self, "Source JSON", "Choose a different destination to keep the loaded OCR JSON unchanged.")
            return

        try:
            exporter(self._load_doc(self.ocr_json_path), path)
            self.statusBar().showMessage(f"File saved: {path}")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Saving failed: {e}")

    def _on_md_scrolled(self, source_id: str, block_num: int, intra_ratio: float):
        if not self.sync_scroll_btn.isChecked():
            return
        src = self.md_viewers[source_id]
        total = src.browser.document().blockCount()
        for target in self.md_viewers.values():
            if target is not src and target.isVisible():
                target.sync_to_block(block_num, total, intra_ratio)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    icon_path = get_app_root() / "myicon.ico"
    if icon_path.exists():
        app.setWindowIcon(QIcon(str(icon_path)))
    window = MainWindow()
    window.show()
    sys.exit(app.exec())