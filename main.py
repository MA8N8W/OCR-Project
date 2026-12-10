import os
import sys
import tempfile
import warnings
from copy import deepcopy
from pathlib import Path

warnings.filterwarnings("ignore", message=".*pin_memory.*")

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
from docling.document_converter import DocumentConverter, ImageFormatOption, PdfFormatOption
from docling.pipeline.vlm_pipeline import VlmPipeline
from docling_core.types.doc import DoclingDocument, ImageRefMode, PictureItem
from PIL import ImageQt
from pydantic import AnyUrl
from PyQt6.QtCore import QSettings, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QIcon, QImage
from PyQt6.QtWidgets import QApplication, QFileDialog, QMessageBox

from llm_translation import ModelListWorker, TranslationWorker, build_system_prompt
from ui import MainWindowUI


def get_app_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def prepare_ocr_preview(document: DoclingDocument) -> tuple[str, dict[str, QImage], list[str]]:
    preview = deepcopy(document)
    images: dict[str, QImage] = {}
    warnings_list = []
    for index, picture in enumerate(preview.pictures, start=1):
        image_ref = picture.image
        if image_ref is None:
            continue
        if not isinstance(image_ref.uri, AnyUrl) or image_ref.uri.scheme != "data":
            warnings_list.append(f"Picture {index} is not embedded in the document.")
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
            warnings_list.append(f"Picture {index} could not be displayed: {error}")
            picture.image = None
            continue
        url = f"ocr-preview://document/picture-{index}"
        images[url] = qt_image
        image_ref.uri = AnyUrl(url)

    return preview.export_to_markdown(image_mode=ImageRefMode.REFERENCED), images, warnings_list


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
            self._run_vlm() if self.vlm_mode else self._run_ocr()
        except Exception as e:
            try:
                Path(self.output_path).unlink(missing_ok=True)
                self.completed.emit(False, str(e))
            except OSError as cleanup_error:
                self.completed.emit(False, f"{e}; failed to remove incomplete OCR JSON: {cleanup_error}")

    def _run_vlm(self):
        devices = {"auto": AcceleratorDevice.AUTO, "cpu": AcceleratorDevice.CPU, "cuda": AcceleratorDevice.CUDA}
        if self.selected_config not in devices:
            raise ValueError(f"Unsupported VLM device: {self.selected_config}")
        if self.selected_config == "cuda":
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA was selected, but PyTorch cannot access a CUDA device.")

        options = VlmPipelineOptions(
            vlm_options=VlmConvertOptions.from_preset(
                self.selected_engine, engine_options=TransformersVlmEngineOptions()
            ),
            accelerator_options=AcceleratorOptions(num_threads=4, device=devices[self.selected_config]),
            generate_picture_images=self.extract_pictures,
        )
        self._convert(options)

    def _run_ocr(self):
        pipeline_options = PdfPipelineOptions(do_ocr=True)
        device = AcceleratorDevice.CPU

        if self.selected_engine == "TesseractCLI":
            ocr_opts = TesseractCliOcrOptions(force_full_page_ocr=True, lang=[self.selected_lang or "eng"])
        elif self.selected_engine == "EasyOCR":
            use_cuda = self.selected_config == "cuda"
            ocr_opts = EasyOcrOptions(force_full_page_ocr=True, use_gpu=use_cuda, lang=[self.selected_lang or "en"])
            if use_cuda:
                device = AcceleratorDevice.CUDA
        elif self.selected_engine == "RapidOCR":
            rapid_params = {"EngineConfig.openvino.inference_num_threads": 4} if self.selected_config == "openvino" else {}
            if self.selected_config == "torch":
                device = AcceleratorDevice.CUDA
            ocr_opts = RapidOcrOptions(
                force_full_page_ocr=True, backend=self.selected_config,
                rapidocr_params=rapid_params, lang=[self.selected_lang or "en"],
            )
        else:
            raise ValueError(f"Unsupported OCR engine: {self.selected_engine}")

        pipeline_options.ocr_options = ocr_opts
        pipeline_options.accelerator_options = AcceleratorOptions(num_threads=4, device=device)
        pipeline_options.generate_picture_images = self.extract_pictures
        self._convert(pipeline_options)

    def _convert(self, options: PdfPipelineOptions | VlmPipelineOptions):
        is_vlm = isinstance(options, VlmPipelineOptions)
        pdf_opts = PdfFormatOption(pipeline_cls=VlmPipeline, pipeline_options=options) if is_vlm else PdfFormatOption(pipeline_options=options)
        img_opts = ImageFormatOption(pipeline_cls=VlmPipeline, pipeline_options=options) if is_vlm else ImageFormatOption(pipeline_options=options)

        converter = DocumentConverter(
            allowed_formats=[InputFormat.PDF, InputFormat.IMAGE],
            format_options={InputFormat.PDF: pdf_opts, InputFormat.IMAGE: img_opts},
        )
        result = converter.convert(self.input_path)
        if result.status != ConversionStatus.SUCCESS:
            details = "; ".join(error.error_message for error in result.errors)
            raise RuntimeError(f"Conversion status: {result.status.value}" + (f". {details}" if details else ""))
        result.document.save_as_json(self.output_path)
        self.completed.emit(True, self.output_path)

class MainWindow(MainWindowUI):
    def __init__(self):
        super().__init__()
        self.input_path: str | None = None
        self.ocr_json_path: Path | None = None
        self.ocr_running = False
        self.sync_scroll_enabled = False
        self._ocr_temp_dir = tempfile.TemporaryDirectory(prefix="docling-ocr-")
        self.config = Config()

        self.translation_json_path: Path | None = None
        self.translation_running = False
        self.translation_cancel_reason: str | None = None
        self.health_worker = None
        self.model_list_worker = None
        self.translation_worker = None
        self.translation_health_timer = QTimer(self)
        self.translation_health_timer.setInterval(5000)

        self._connect_signals()
        self._update_ocr_controls()
        self._update_prompt_button()
        self._refresh_translation_models()

    def _connect_signals(self):
        self.open_action.triggered.connect(self.open_triggered)
        self.load_json_action.triggered.connect(self.load_json_triggered)
        self.save_scanned_action.triggered.connect(lambda: self.save_triggered("ocr"))
        self.save_translated_action.triggered.connect(lambda: self.save_triggered("mt"))
        self.ocr_engine_combo.currentTextChanged.connect(self.on_engine_changed)
        self.ocr_start_button.clicked.connect(self.start_ocr_clicked)
        self.ocr_mode_radio.toggled.connect(self._update_ocr_controls)
        self.vlm_model_combo.currentIndexChanged.connect(self._update_ocr_button_state)

        self.translation_health_timer.timeout.connect(self._check_translation_provider)
        self.translation_url_edit.editingFinished.connect(self._refresh_translation_models)
        self.translation_refresh_button.clicked.connect(self._refresh_translation_models)
        self.translation_start_button.clicked.connect(self.start_translation_clicked)
        self.translation_prompt_edit.textChanged.connect(self._update_prompt_button)
        self.translation_prompt_button.popup_requested.connect(self._open_prompt_drawer)

        self.view_synced_scrolling.toggled.connect(self._toggle_sync_scroll)
        for viewer in self.viewers.values():
            viewer.closed_requested.connect(self._sync_view_toggle)
        for md_viewer in self.md_viewers:
            md_viewer.scroll_block_changed.connect(self._on_md_scrolled)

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
            QMessageBox.warning(self, "Translation", "No model selected. Check the provider URL and press Refresh.")
            return
        target = self.translation_target_edit.text().strip()
        if not target:
            answer = QMessageBox.warning(
                self, "Destination language", "The destination language is empty. Continue anyway?",
                QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if answer != QMessageBox.StandardButton.Ok:
                return
        prompt = build_system_prompt(self.translation_source_edit.text(), target, self.translation_prompt_edit.toPlainText())
        output_path = Path(self._ocr_temp_dir.name) / "translation.json"
        self.translation_running = True
        self.translation_cancel_reason = None
        self.translation_start_button.setText("Stop")
        self.statusBar().showMessage("Translating...")
        self.translation_worker = TranslationWorker(
            self.ocr_json_path, output_path, self.translation_url_edit.text().strip(), "", model, prompt,
            not self.translation_disable_thinking_checkbox.isChecked(),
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
        if not self.translation_running or (self.health_worker is not None and self.health_worker.isRunning()):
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
                markdown, images, warnings_list = prepare_ocr_preview(self._load_docling_document(result))
            except Exception as e:
                success, result = False, f"Translation result could not be loaded: {e}"
            else:
                self.translation_json_path = Path(result)
                self._set_markdown_stage_content("mt", markdown, images)
                self.save_translated_action.setEnabled(True)
                self.statusBar().showMessage("Translation completed.")
                self._show_preview_warnings(warnings_list)
                return
        QMessageBox.critical(self, "Error", f"Translation failed: {result}")
        self.statusBar().showMessage(f"Translation failed: {result}")
    def start_ocr_clicked(self):
        vlm_mode = self.vlm_mode_radio.isChecked()
        selected_engine = self.vlm_model_combo.currentData() if vlm_mode else self.ocr_engine_combo.currentText()
        if not self.input_path or not selected_engine:
            QMessageBox.warning(self, "OCR unavailable", "Select an input file and OCR engine before starting OCR.")
            return
        if self.ocr_running:
            return

        self._clear_output_stages()
        with tempfile.NamedTemporaryFile(dir=self._ocr_temp_dir.name, prefix="ocr-result-", suffix=".json", delete=False) as f:
            output_path = f.name

        self.ocr_running = True
        self._update_ocr_controls()
        self.open_action.setEnabled(False)
        self.load_json_action.setEnabled(False)

        self.ocr_worker = OCRWorker(
            self.input_path, output_path, selected_engine,
            (self.vlm_device_combo if vlm_mode else self.ocr_config_combo).currentText().lower(),
            vlm_mode=vlm_mode,
            extract_pictures=self.extract_pictures_checkbox.isChecked(),
            selected_lang=self.ocr_hint_input.text().strip(),
        )
        self.ocr_worker.completed.connect(self.on_ocr_complete)
        self.ocr_worker.start()

    def _update_ocr_button_state(self):
        selected_engine = self.vlm_model_combo.currentData() if self.vlm_mode_radio.isChecked() else self.ocr_engine_combo.currentText()
        self.ocr_start_button.setEnabled(bool(self.input_path and selected_engine) and not self.ocr_running)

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
            self, "Open File", "",
            "PDF Files (*.pdf);;Image Files (*.bmp *.png *.jpg *.jpeg *.webp *.tiff);;All Files (*)",
        )
        if not input_path:
            self.statusBar().showMessage("Current document unchanged")
            return
        self.statusBar().showMessage("File selected: " + input_path)
        self.input_path = input_path
        self.input_viewer.load_file(input_path)
        self._clear_output_stages()
        self._update_ocr_button_state()

    def load_json_triggered(self):
        json_path, _ = QFileDialog.getOpenFileName(self, "Load JSON", "", "Docling JSON (*.json);;All Files (*)")
        if not json_path:
            self.statusBar().showMessage("No JSON loaded")
            return
        try:
            markdown, images, warnings_list = prepare_ocr_preview(self._load_docling_document(json_path))
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Could not load JSON: {e}")
            self.statusBar().showMessage(f"Could not load JSON: {e}")
            return
        self._clear_output_stages()
        self.ocr_json_path = Path(json_path)
        self._set_markdown_stage_content("ocr", markdown, images)
        self.save_scanned_action.setEnabled(True)
        self.statusBar().showMessage("OCR loaded: " + json_path)
        self._show_preview_warnings(warnings_list)

    def _load_docling_document(self, json_path: str | Path):
        return DocumentConverter(allowed_formats=[InputFormat.JSON_DOCLING]).convert(str(json_path)).document

    def _set_markdown_stage_content(self, stage_id: str, markdown: str, images: dict[str, QImage] | None = None):
        self.md_viewers_by_stage[stage_id].set_content(markdown, images)

    def _show_preview_warnings(self, warnings_list: list[str]):
        if warnings_list:
            QMessageBox.warning(self, "Preview pictures", "Some pictures could not be displayed:\n\n" + "\n".join(warnings_list))

    def _clear_output_stages(self):
        self.ocr_json_path = None
        self.translation_json_path = None
        self.save_scanned_action.setEnabled(False)
        self.save_translated_action.setEnabled(False)
        for stage_id in ("ocr", "mt"):
            self.md_viewers_by_stage[stage_id].set_content("")

    def _sync_view_toggle(self, stage_id: str):
        if button := self.view_toggle_buttons.get(stage_id):
            button.setChecked(False)

    def _toggle_sync_scroll(self, checked: bool):
        self.sync_scroll_enabled = checked

    def _on_md_scrolled(self, source_id: str, block_num: int, intra_ratio: float):
        if not self.sync_scroll_enabled:
            return
        if source_viewer := self.md_viewers_by_stage.get(source_id):
            source_total = source_viewer.browser.document().blockCount()
            for target_viewer in self.md_viewers:
                if target_viewer is not source_viewer and target_viewer.isVisible():
                    target_viewer.sync_to_block(block_num, source_total, intra_ratio)

    def _save_with_pictures(self, document, output_path: Path, selected_filter: str):
        pictures = [item for item, _ in document.iterate_items() if isinstance(item, PictureItem) and item.image is not None]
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
            with tempfile.NamedTemporaryFile(dir=output_path.parent, prefix=".ocr-export-", delete=False) as temporary_file:
                temporary_path = Path(temporary_file.name)

            if "Markdown" in selected_filter or "HTML" in selected_filter:
                export_document = deepcopy(document)
                for page in export_document.pages.values():
                    page.image = None
                if "Markdown" in selected_filter:
                    export_document.save_as_markdown(temporary_path, artifacts_dir=Path(name), image_mode=ImageRefMode.REFERENCED)
                else:
                    export_document.save_as_html(temporary_path, artifacts_dir=Path(name), image_mode=ImageRefMode.REFERENCED)
            else:
                for number, picture in enumerate(pictures, start=1):
                    if picture.image is None or picture.image.pil_image is None:
                        raise ValueError(f"Picture {number} has no accessible image.")
                    picture.image.pil_image.save(artifacts_dir / f"picture_{number:04}.png", format="PNG")
                if "Plain Text" in selected_filter:
                    temporary_path.write_text(document.export_to_text(), encoding="utf-8")
                elif "JSON Document Structure" in selected_filter:
                    document.save_as_json(temporary_path)
                else:
                    raise ValueError(f"Unsupported output format: {selected_filter}")
            temporary_path.replace(output_path)
        except Exception as e:
            raise RuntimeError(f"{e}. Partial picture files may remain in {artifacts_dir}.") from e
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()

    def save_triggered(self, stage="ocr"):
        source_path = self.ocr_json_path if stage == "ocr" else self.translation_json_path
        if source_path is None:
            QMessageBox.warning(self, "No output", "Run OCR or translation before saving this output.")
            return

        filters = (
            "Plain Text (*.txt);;Markdown Document (*.md);;"
            "HTML (*.html);;JSON Document Structure (*.json)"
        )
        output_path, selected_filter = QFileDialog.getSaveFileName(self, "Save", "", filters)
        if not output_path:
            self.statusBar().showMessage("No file saved")
            return

        ext_map = {"Plain Text": ".txt", "Markdown": ".md", "HTML": ".html", "JSON Document Structure": ".json"}
        for key, ext in ext_map.items():
            if key in selected_filter and not output_path.endswith(ext):
                output_path += ext

        if any(p is not None and Path(output_path).resolve() == p.resolve() for p in (self.ocr_json_path, self.translation_json_path) if p):
            QMessageBox.warning(self, "Source JSON", "Choose a different destination to keep the intermediate documents unchanged.")
            return

        try:
            self._save_with_pictures(self._load_docling_document(source_path), Path(output_path), selected_filter)
            self.statusBar().showMessage("File saved: " + output_path)
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Saving failed: {e}")
            self.statusBar().showMessage(f"Saving failed: {e}")

    def on_engine_changed(self, ocr_engine_name: str):
        self.ocr_config_combo.clear()
        self.ocr_hint_input.setPlaceholderText(
            {"TesseractCLI": "eng", "EasyOCR": "en", "RapidOCR": "en"}.get(ocr_engine_name, "en")
        )
        #if engine_name == "TesseractCLI":
        configs = {"EasyOCR": ["CPU", "CUDA"], "RapidOCR": ["Torch", "OpenVino", "ONNXRuntime"]}.get(ocr_engine_name, [])
        self.ocr_config_combo.addItems(configs)
        self.ocr_config_combo.setEnabled(self.ocr_config_combo.count() > 1)
        self._update_ocr_button_state()

    def on_ocr_complete(self, success, result):
        self.ocr_running = False
        if success:
            try:
                markdown, images, warnings_list = prepare_ocr_preview(self._load_docling_document(result))
            except Exception as e:
                self.ocr_json_path = None
                QMessageBox.critical(self, "Error", f"OCR result could not be loaded: {e}")
                self.statusBar().showMessage(f"OCR result could not be loaded: {e}")
            else:
                self.ocr_json_path = Path(result)
                self._set_markdown_stage_content("ocr", markdown, images)
                self.save_scanned_action.setEnabled(True)
                if warnings_list:
                    self._show_preview_warnings(warnings_list)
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
