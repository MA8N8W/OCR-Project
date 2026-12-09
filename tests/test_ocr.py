import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image
from PyQt6.QtWidgets import QApplication
from docling.datamodel.base_models import ConversionStatus, InputFormat
from docling.datamodel.pipeline_options import AcceleratorDevice, VlmPipelineOptions
from docling.pipeline.vlm_pipeline import VlmPipeline
from docling_core.types.doc import (
    BoundingBox, DocItemLabel, DoclingDocument, ImageRef, ProvenanceItem, Size,
)

import main


class OCRTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        with patch.object(main, "InputViewer", lambda: main.BaseViewer("input", "Input")):
            self.window = main.MainWindow()
        self.addCleanup(self.window.close)
        self.addCleanup(self.window._ocr_temp_dir.cleanup)

    def test_mode_switch_and_worker_snapshot(self):
        window = self.window
        self.assertTrue(window.ocr_controls.isEnabled())
        self.assertFalse(window.vlm_controls.isEnabled())
        self.assertFalse(window.extract_pictures_checkbox.isChecked())
        self.assertFalse(window.ocr_start_button.isEnabled())

        window.input_path = "scan.pdf"
        window._update_ocr_button_state()
        self.assertTrue(window.ocr_start_button.isEnabled())
        window.vlm_mode_radio.setChecked(True)
        self.assertFalse(window.ocr_controls.isEnabled())
        self.assertTrue(window.vlm_controls.isEnabled())
        window.vlm_model_combo.setCurrentIndex(1)
        window.vlm_device_combo.setCurrentText("CPU")
        window.extract_pictures_checkbox.setChecked(True)
        with patch.object(main, "OCRWorker") as worker:
            window.start_ocr_clicked()
        args, kwargs = worker.call_args
        self.assertEqual(args[2:], ("smoldocling", "cpu"))
        self.assertEqual(
            kwargs,
            {"vlm_mode": True, "extract_pictures": True, "selected_lang": ""},
        )
        self.assertFalse(window.ocr_start_button.isEnabled())
        self.assertFalse(window.ocr_mode_radio.isEnabled())
        self.assertFalse(window.extract_pictures_checkbox.isEnabled())
        window.ocr_running = False

    def test_ocr_hint_input_uses_engine_language_code(self):
        window = self.window
        self.assertIsInstance(window.ocr_hint_input, main.QLineEdit)
        self.assertEqual(window.ocr_hint_input.placeholderText(), "eng")
        for engine, placeholder in (
            ("EasyOCR", "en"),
            ("RapidOCR", "en"),
            ("TesseractCLI", "eng"),
        ):
            window.ocr_engine_combo.setCurrentText(engine)
            self.assertEqual(window.ocr_hint_input.placeholderText(), placeholder)

        window.ocr_hint_input.setText("de")
        window.input_path = "scan.pdf"
        with patch.object(main, "OCRWorker") as worker_factory:
            window.start_ocr_clicked()
        self.assertEqual(worker_factory.call_args.kwargs["selected_lang"], "de")
        window.ocr_running = False

        worker = main.OCRWorker(
            "scan.pdf", str(self.root / "output.json"), "EasyOCR", "cpu",
            selected_lang="de",
        )
        with patch.object(worker, "_convert") as convert:
            worker._run_ocr()
        options = convert.call_args.args[0]
        self.assertEqual(options.ocr_options.lang, ["de"])

        for engine, config, default_lang in (
            ("TesseractCLI", "", "eng"),
            ("EasyOCR", "cpu", "en"),
            ("RapidOCR", "torch", "en"),
        ):
            with self.subTest(engine=engine):
                worker = main.OCRWorker(
                    "scan.pdf", str(self.root / "output.json"), engine, config,
                )
                with patch.object(worker, "_convert") as convert:
                    worker._run_ocr()
                options = convert.call_args.args[0]
                self.assertEqual(options.ocr_options.lang, [default_lang])

    def test_pipeline_options_for_both_modes_and_formats(self):
        for vlm, engine, device, extract in (
            (False, "TesseractCLI", "", False),
            (False, "TesseractCLI", "", True),
            (True, "granite_docling", "cpu", False),
            (True, "smoldocling", "auto", True),
        ):
            with self.subTest(vlm=vlm, engine=engine, extract=extract):
                result = SimpleNamespace(
                    status=ConversionStatus.SUCCESS,
                    document=Mock(),
                    errors=[],
                )
                with patch.object(main, "DocumentConverter") as converter:
                    converter.return_value.convert.return_value = result
                    worker = main.OCRWorker(
                        "input.pdf", str(self.root / "output.json"),
                        engine, device, vlm_mode=vlm, extract_pictures=extract,
                    )
                    completed = Mock()
                    worker.completed.connect(completed)
                    worker.run()
                    completed.assert_called_once_with(True, str(self.root / "output.json"))
                    options = converter.call_args.kwargs["format_options"]
                    pdf = options[InputFormat.PDF]
                    image = options[InputFormat.IMAGE]
                    self.assertEqual(pdf.pipeline_options.generate_picture_images, extract)
                    self.assertEqual(image.pipeline_options.generate_picture_images, extract)
                    if vlm:
                        self.assertIs(pdf.pipeline_cls, VlmPipeline)
                        self.assertIs(image.pipeline_cls, VlmPipeline)
                        self.assertIsInstance(pdf.pipeline_options, VlmPipelineOptions)
                        self.assertEqual(
                            pdf.pipeline_options.accelerator_options.device,
                            AcceleratorDevice.CPU if device == "cpu" else AcceleratorDevice.AUTO,
                        )

    def test_partial_conversion_and_unavailable_cuda_are_reported(self):
        worker = main.OCRWorker("input.pdf", str(self.root / "partial.json"), "granite_docling", "cpu", True)
        completed = Mock()
        worker.completed.connect(completed)
        result = SimpleNamespace(
            status=ConversionStatus.PARTIAL_SUCCESS,
            errors=[SimpleNamespace(error_message="page failed")],
        )
        with patch.object(main, "DocumentConverter") as converter:
            converter.return_value.convert.return_value = result
            worker.run()
        self.assertFalse(completed.call_args.args[0])
        self.assertIn("page failed", completed.call_args.args[1])

        worker = main.OCRWorker("input.pdf", str(self.root / "cuda.json"), "granite_docling", "cuda", True)
        completed = Mock()
        worker.completed.connect(completed)
        with patch("torch.cuda.is_available", return_value=False):
            worker.run()
        self.assertFalse(completed.call_args.args[0])
        self.assertIn("CUDA", completed.call_args.args[1])

    def _document(self, with_picture=True):
        document = DoclingDocument(name="sample")
        document.add_text(label=DocItemLabel.TEXT, text="Recognized text")
        if with_picture:
            image = Image.new("RGB", (8, 8), "red")
            document.add_picture(image=ImageRef.from_pil(image, dpi=72))
        return document

    def test_picture_json_roundtrip_and_all_export_formats(self):
        source = self.root / "intermediate.json"
        self._document().save_as_json(source)
        document = self.window._load_docling_document(source)
        existing = self.root / "result_artifacts"
        existing.mkdir()
        (existing / "keep.txt").write_text("keep", encoding="utf-8")
        cases = (
            ("Plain Text", "txt"),
            ("Markdown", "md"),
            ("HTML", "html"),
            ("JSON Document Structure", "json"),
        )
        for filter_name, extension in cases:
            with self.subTest(format=extension):
                output = self.root / f"result.{extension}"
                self.window._save_with_pictures(document, output, filter_name)
                self.assertTrue(output.is_file())
                artifact_folders = sorted(self.root.glob("result_artifacts*"))
                artifacts = artifact_folders[-1]
                images = list(artifacts.glob("*.png"))
                self.assertEqual(len(images), 1)
                with Image.open(images[0]) as image:
                    self.assertEqual(image.getpixel((0, 0)), (255, 0, 0))
                content = output.read_text(encoding="utf-8")
                if extension in ("md", "html"):
                    self.assertIn(f"{artifacts.name}/{images[0].name}", content)
                elif extension == "json":
                    reloaded = self.window._load_docling_document(output)
                    self.assertEqual(reloaded.pictures[0].image.pil_image.size, (8, 8))
        self.assertEqual((existing / "keep.txt").read_text(encoding="utf-8"), "keep")

    def test_retained_page_image_does_not_create_unrequested_picture_files(self):
        document = self._document(False)
        document.add_page(
            page_no=1, size=Size(width=8, height=8),
            image=ImageRef.from_pil(Image.new("RGB", (8, 8), "blue"), dpi=72),
        )
        document.add_picture(prov=ProvenanceItem(
            page_no=1, bbox=BoundingBox(l=0, t=0, r=8, b=8), charspan=(0, 0)
        ))
        output = self.root / "no-extraction.md"
        self.window._save_with_pictures(document, output, "Markdown")
        self.assertFalse((self.root / "no-extraction_artifacts").exists())

        document.add_picture(image=ImageRef.from_pil(Image.new("RGB", (8, 8), "red"), dpi=72))
        output = self.root / "partial-extraction.md"
        self.window._save_with_pictures(document, output, "Markdown")
        self.assertEqual(len(list((self.root / "partial-extraction_artifacts").glob("*.png"))), 1)

    def test_no_pictures_creates_no_artifacts_and_failure_preserves_existing_output(self):
        output = self.root / "result.txt"
        self.window._save_with_pictures(self._document(False), output, "Plain Text")
        self.assertIn("Recognized text", output.read_text(encoding="utf-8"))
        self.assertFalse((self.root / "result_artifacts").exists())

        output.write_text("original", encoding="utf-8")
        with patch.object(Image.Image, "save", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(RuntimeError, "disk full"):
                self.window._save_with_pictures(self._document(), output, "Plain Text")
        self.assertEqual(output.read_text(encoding="utf-8"), "original")


if __name__ == "__main__":
    unittest.main()
