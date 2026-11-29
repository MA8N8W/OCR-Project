import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image
from pydantic import AnyUrl
from PyQt6.QtCore import QUrl
from PyQt6.QtGui import QTextDocument
from PyQt6.QtWidgets import QApplication
from docling_core.types.doc import (
    BoundingBox, DocItemLabel, DoclingDocument, ImageRef, ProvenanceItem, Size,
)

import main
from viewers import MDViewer


def image_formats(document):
    formats = []
    block = document.begin()
    while block.isValid():
        iterator = block.begin()
        while not iterator.atEnd():
            fragment = iterator.fragment()
            if fragment.isValid() and fragment.charFormat().isImageFormat():
                formats.append(fragment.charFormat().toImageFormat())
            iterator += 1
        block = block.next()
    return formats


class OCRPreviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        with patch.object(main, "InputViewer", lambda: main.BaseViewer("input", "Input")):
            self.window = main.MainWindow()
        self.addCleanup(self.window.close)
        self.addCleanup(self.window._ocr_temp_dir.cleanup)

    def make_document(self):
        document = DoclingDocument(name="sample")
        document.add_text(label=DocItemLabel.TEXT, text="Before picture")
        document.add_picture(image=ImageRef.from_pil(
            Image.new("RGB", (800, 400), "red"), dpi=72
        ))
        document.add_text(label=DocItemLabel.TEXT, text="After picture")
        return document

    def test_inline_image_resizes_and_survives_raw_toggle(self):
        document = self.make_document()
        markdown, images, warnings = main.prepare_ocr_preview(document)
        self.assertEqual(warnings, [])
        self.assertEqual(document.pictures[0].image.uri.scheme, "data")
        self.assertLess(markdown.index("Before picture"), markdown.index("![Image]"))
        self.assertLess(markdown.index("![Image]"), markdown.index("After picture"))
        self.assertNotIn("base64", markdown)

        viewer = MDViewer("ocr", "OCR")
        self.addCleanup(viewer.close)
        viewer.resize(300, 300)
        viewer.show()
        self.app.processEvents()
        viewer.set_content(markdown, images)
        self.app.processEvents()
        formats = image_formats(viewer.browser.document())
        self.assertEqual(len(formats), 1)
        self.assertLessEqual(formats[0].width(), viewer.browser.viewport().width())
        self.assertAlmostEqual(formats[0].height(), formats[0].width() / 2)
        first_width = formats[0].width()
        resource = viewer.browser.document().resource(
            QTextDocument.ResourceType.ImageResource, QUrl(formats[0].name())
        )
        self.assertEqual(resource.pixelColor(0, 0).name(), "#ff0000")
        pixels = viewer.browser.grab().toImage()
        self.assertTrue(any(
            pixels.pixelColor(x, y).red() > 200
            and pixels.pixelColor(x, y).green() < 30
            and pixels.pixelColor(x, y).blue() < 30
            for x in range(pixels.width()) for y in range(pixels.height())
        ))

        viewer.toggle_md_btn.click()
        self.assertEqual(viewer.browser.toPlainText(), markdown)
        self.assertIn("ocr-preview://", viewer.browser.toPlainText())
        viewer.toggle_md_btn.click()
        self.assertEqual(len(image_formats(viewer.browser.document())), 1)
        viewer.resize(500, 300)
        self.app.processEvents()
        wider = image_formats(viewer.browser.document())[0]
        self.assertGreater(wider.width(), first_width)
        self.assertAlmostEqual(wider.height(), wider.width() / 2)
        viewer.resize(1100, 300)
        self.app.processEvents()
        self.assertEqual(image_formats(viewer.browser.document())[0].width(), 800)

    def test_page_image_alone_is_not_previewed_and_stale_resources_are_cleared(self):
        document = DoclingDocument(name="page-only")
        document.add_page(
            page_no=1, size=Size(width=20, height=20),
            image=ImageRef.from_pil(Image.new("RGB", (20, 20), "blue"), dpi=72),
        )
        document.add_picture(prov=ProvenanceItem(
            page_no=1, bbox=BoundingBox(l=0, t=0, r=20, b=20), charspan=(0, 0)
        ))
        markdown, images, warnings = main.prepare_ocr_preview(document)
        self.assertEqual(images, {})
        self.assertEqual(warnings, [])
        self.assertIn("<!-- image -->", markdown)

        viewer = MDViewer("ocr", "OCR")
        self.addCleanup(viewer.close)
        markdown, images, _ = main.prepare_ocr_preview(self.make_document())
        url = next(iter(images))
        viewer.set_content(markdown, images)
        viewer.toggle_md_btn.click()
        viewer.set_content("")
        self.assertIsNone(viewer.browser.document().resource(
            QTextDocument.ResourceType.ImageResource, QUrl(url)
        ))
        viewer.toggle_md_btn.click()
        self.assertEqual(image_formats(viewer.browser.document()), [])

    def test_multiple_pictures_keep_order_and_indented_pictures_fit(self):
        document = self.make_document()
        document.add_picture(image=ImageRef.from_pil(
            Image.new("RGB", (200, 100), "blue"), dpi=72
        ))
        markdown, images, warnings = main.prepare_ocr_preview(document)
        self.assertEqual(warnings, [])
        self.assertLess(markdown.index("picture-1"), markdown.index("After picture"))
        self.assertLess(markdown.index("After picture"), markdown.index("picture-2"))

        viewer = MDViewer("ocr", "OCR")
        self.addCleanup(viewer.close)
        viewer.resize(300, 300)
        viewer.show()
        self.app.processEvents()
        viewer.set_content(markdown, images)
        self.assertEqual(
            [fmt.name() for fmt in image_formats(viewer.browser.document())],
            list(images),
        )

        first_url = next(iter(images))
        for prefix in ("> ", "- "):
            with self.subTest(prefix=prefix):
                viewer.set_content(f"{prefix}![Image]({first_url})", images)
                self.app.processEvents()
                self.assertEqual(viewer.browser.horizontalScrollBar().maximum(), 0)

    def test_resize_preserves_scroll_and_image_after_text_zoom(self):
        document = self.make_document()
        for number in range(70):
            document.add_text(label=DocItemLabel.TEXT, text=f"Line {number}")
        markdown, images, _ = main.prepare_ocr_preview(document)
        viewer = MDViewer("ocr", "OCR")
        self.addCleanup(viewer.close)
        viewer.resize(300, 300)
        viewer.show()
        self.app.processEvents()
        viewer.set_content(markdown, images)
        self.app.processEvents()
        scrollbar = viewer.browser.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum() // 2)
        position = scrollbar.value()
        viewer.resize(500, 300)
        self.app.processEvents()
        self.assertEqual(scrollbar.value(), position)
        viewer.browser.zoomIn(2)
        self.app.processEvents()
        self.assertEqual(len(image_formats(viewer.browser.document())), 1)

    def test_unavailable_or_nonembedded_images_report_warning(self):
        document = self.make_document()
        document.pictures[0].image.uri = AnyUrl("https://example.invalid/image.png")
        markdown, images, warnings = main.prepare_ocr_preview(document)
        self.assertIn("<!-- image -->", markdown)
        self.assertEqual(images, {})
        self.assertIn("not embedded", warnings[0])

        document = self.make_document()
        document.pictures[0].image.uri = AnyUrl("data:image/png;base64,invalid")
        document.pictures[0].image._pil = None
        markdown, images, warnings = main.prepare_ocr_preview(document)
        self.assertIn("<!-- image -->", markdown)
        self.assertEqual(images, {})
        self.assertIn("could not be displayed", warnings[0])

    def test_completed_ocr_and_loaded_json_show_embedded_picture(self):
        source = Path(self.directory.name) / "result.json"
        self.make_document().save_as_json(source)
        with patch.object(main.QMessageBox, "information"):
            self.window.on_ocr_complete(True, str(source))
        self.assertEqual(len(self.window.ocr_viewer._images), 1)
        self.assertEqual(len(image_formats(self.window.ocr_viewer.browser.document())), 1)

        self.window._clear_output_stages()
        self.assertEqual(self.window.ocr_viewer._images, {})
        self.window.extract_pictures_checkbox.setChecked(False)
        with patch.object(main.QFileDialog, "getOpenFileName", return_value=(str(source), "")):
            self.window.load_ocr_json_triggered()
        self.assertEqual(len(self.window.ocr_viewer._images), 1)
        self.assertEqual(len(image_formats(self.window.ocr_viewer.browser.document())), 1)

    def test_loading_unavailable_picture_warns_but_retains_text(self):
        source = Path(self.directory.name) / "external.json"
        document = self.make_document()
        document.pictures[0].image.uri = AnyUrl("https://example.invalid/image.png")
        document.save_as_json(source)
        with (
            patch.object(main.QFileDialog, "getOpenFileName", return_value=(str(source), "")),
            patch.object(main.QMessageBox, "warning") as warning,
        ):
            self.window.load_ocr_json_triggered()
        warning.assert_called_once()
        self.assertIn("Before picture", self.window.ocr_viewer.browser.toPlainText())
        self.assertEqual(self.window.ocr_viewer._images, {})


if __name__ == "__main__":
    unittest.main()
