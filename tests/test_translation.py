import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication, QMessageBox
from docling_core.types.doc import (
    BoundingBox, DocItemLabel, DoclingDocument, ImageRef, ProvenanceItem,
    RefItem, RichTableCell, TableCell, TableData,
)

import main
import translation


def pkg(source, target, name=None):
    return SimpleNamespace(
        from_code=source, to_code=target, from_name=source, to_name=target,
        type="translate", package_path=Path(name or f"{source}-{target}"),
        package_version="1",
    )


class FakeTranslator:
    def __init__(self, source, target, package):
        self.package = package

    def translate(self, text):
        return f"{self.package.to_code}({text})"


class TranslationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.packages = [pkg("en", "de"), pkg("de", "fr"), pkg("en", "fr")]
        self.package_patch = patch.object(
            translation.package, "get_installed_packages", return_value=self.packages
        )
        self.package_patch.start()
        self.addCleanup(self.package_patch.stop)
        with patch.object(main, "InputViewer", lambda: main.BaseViewer("input", "Input")):
            self.window = main.MainWindow()
        self.addCleanup(self.window.close)
        self.addCleanup(self.window._ocr_temp_dir.cleanup)

    def make_document(self):
        document = DoclingDocument(name="sample")
        document.add_page(page_no=1, size={"width": 100, "height": 100})
        document.add_text(
            label=DocItemLabel.TEXT, text="Hello",
            prov=ProvenanceItem(
                page_no=1, bbox=BoundingBox(l=1, t=1, r=10, b=10), charspan=(0, 5)
            ),
        )
        document.add_picture(image=ImageRef.from_pil(Image.new("RGB", (4, 4), "red"), dpi=72))
        document.add_code(text="print('Hello')")
        document.add_formula(text="x = 1")
        data = TableData(num_rows=1, num_cols=2, table_cells=[
            TableCell(
                start_row_offset_idx=0, end_row_offset_idx=1,
                start_col_offset_idx=0, end_col_offset_idx=1, text="World",
            ),
        ])
        table = document.add_table(data=data)
        nested = document.add_text(label=DocItemLabel.TEXT, text="Hello", parent=table)
        table.data.table_cells.append(RichTableCell(
            start_row_offset_idx=0, end_row_offset_idx=1,
            start_col_offset_idx=1, end_col_offset_idx=2, text="Hello",
            ref=RefItem(cref=nested.self_ref),
        ))
        return document

    def test_direct_and_indirect_routes_respect_disabled_packages(self):
        registry = self.window.package_registry
        self.assertEqual(translation.find_route(registry.enabled(), "en", "fr", True), [self.packages[2]])
        registry.disabled.add(self.packages[2].package_path)
        with self.assertRaisesRegex(ValueError, "direct"):
            translation.find_route(registry.enabled(), "en", "fr", False)
        self.assertEqual(
            translation.find_route(registry.enabled(), "en", "fr", True),
            self.packages[:2],
        )
        registry.disabled.add(self.packages[1].package_path)
        with self.assertRaisesRegex(ValueError, "No route"):
            translation.find_route(registry.enabled(), "en", "fr", True)

    def test_language_choices_follow_enabled_direct_and_indirect_routes(self):
        window = self.window
        registry = window.package_registry
        registry.available = [pkg("en", "es")]
        registry.disabled.add(self.packages[2].package_path)
        window._refresh_translation_languages()
        source = window.translation_source_combo
        target = window.translation_target_combo
        self.assertNotEqual(source.findData("en"), -1)
        self.assertNotEqual(source.findData("de"), -1)
        self.assertEqual(source.findData("fr"), -1)
        self.assertEqual(target.findData("de"), -1)

        source.setCurrentIndex(source.findData("en"))
        self.assertNotEqual(target.findData("de"), -1)
        self.assertEqual(target.findData("fr"), -1)
        self.assertEqual(target.findData("es"), -1)
        target.setCurrentIndex(target.findData("de"))
        window.translation_indirect_checkbox.setChecked(True)
        self.assertEqual(source.currentData(), "en")
        self.assertEqual(target.currentData(), "de")
        self.assertNotEqual(target.findData("fr"), -1)
        target.setCurrentIndex(target.findData("fr"))
        window.translation_indirect_checkbox.setChecked(False)
        self.assertEqual(source.currentData(), "en")
        self.assertIsNone(target.currentData())
        self.assertEqual(target.findData("fr"), -1)

    def test_package_switches_refresh_choices_and_empty_state(self):
        window = self.window
        source = window.translation_source_combo
        target = window.translation_target_combo
        source.setCurrentIndex(source.findData("en"))
        target.setCurrentIndex(target.findData("de"))
        dialog = translation.PackageDialog(window.package_registry)
        self.addCleanup(dialog.close)
        dialog.changed.connect(window._refresh_translation_languages)
        dialog.installed_list.item(0).setCheckState(Qt.CheckState.Unchecked)
        self.assertEqual(source.currentData(), "en")
        self.assertIsNone(target.currentData())
        self.assertEqual(target.findData("de"), -1)
        self.assertNotEqual(target.findData("fr"), -1)
        dialog.installed_list.item(2).setCheckState(Qt.CheckState.Unchecked)
        self.assertIsNone(source.currentData())
        self.assertEqual(source.findData("en"), -1)
        dialog.installed_list.item(1).setCheckState(Qt.CheckState.Unchecked)
        self.assertEqual(source.currentText(), "No enabled packages")
        self.assertIn("Manage Packages", source.toolTip())
        self.assertFalse(source.isEnabled())
        self.assertFalse(target.isEnabled())
        self.assertFalse(window.translation_start_button.isEnabled())

        dialog.installed_list.item(0).setCheckState(Qt.CheckState.Checked)
        self.assertTrue(source.isEnabled())
        self.assertNotEqual(source.findData("en"), -1)
        self.assertIsNone(source.currentData())

    def test_language_choices_update_on_source_and_package_changes(self):
        window = self.window
        source = window.translation_source_combo
        target = window.translation_target_combo
        source.setCurrentIndex(source.findData("en"))
        target.setCurrentIndex(target.findData("fr"))
        source.setCurrentIndex(source.findData("de"))
        self.assertEqual(target.currentData(), "fr")
        self.assertEqual(target.findData("de"), -1)
        self.assertEqual(target.findData("en"), -1)

        self.packages.remove(self.packages[1])
        window._refresh_translation_languages()
        self.assertIsNone(source.currentData())
        self.assertIsNone(target.currentData())
        self.assertEqual(source.findData("de"), -1)

    def test_route_cycles_do_not_offer_source_or_override_direct_routes(self):
        packages = self.packages + [pkg("fr", "en"), pkg("en", "en")]
        routes = translation.reachable_routes(packages, "en", True)
        self.assertEqual(set(routes), {"de", "fr"})
        self.assertEqual(routes["fr"], [self.packages[2]])

    def test_structured_translation_keeps_source_pictures_and_cell_references(self):
        document = self.make_document()
        with patch.object(translation.translate, "PackageTranslation", FakeTranslator):
            output = translation.translate_document(document, self.packages[:2])
        self.assertEqual(document.texts[0].text, "Hello")
        self.assertEqual(output.texts[0].text, "fr(de(Hello))")
        self.assertEqual(output.texts[0].orig, "fr(de(Hello))")
        self.assertEqual(output.texts[0].prov, [])
        self.assertEqual(len(document.texts[0].prov), 1)
        self.assertEqual(output.texts[1].text, "print('Hello')")
        self.assertEqual(output.texts[2].text, "x = 1")
        cells = output.tables[0].data.table_cells
        self.assertEqual(cells[0].text, "fr(de(World))")
        self.assertEqual(cells[1].text, "fr(de(Hello))")
        self.assertEqual(output.pictures[0].image.pil_image.getpixel((0, 0)), (255, 0, 0))
        path = self.root / "translated.json"
        output.save_as_json(path)
        self.assertIn("fr(de(World))", DoclingDocument.load_from_json(path).export_to_markdown())

    def test_package_dialog_switches_session_state_without_uninstall(self):
        registry = self.window.package_registry
        with patch.object(translation.package, "uninstall") as uninstall:
            dialog = translation.PackageDialog(registry)
            self.addCleanup(dialog.close)
            dialog.installed_list.item(0).setCheckState(Qt.CheckState.Unchecked)
            self.assertIn(self.packages[0].package_path, registry.disabled)
            self.assertEqual(len(registry.enabled()), 2)
            dialog.installed_list.item(0).setCheckState(Qt.CheckState.Checked)
            self.assertEqual(registry.disabled, set())
            uninstall.assert_not_called()
        self.assertEqual(translation.PackageRegistry().disabled, set())

    def test_worker_preview_save_and_failure_preserve_source_and_previous_translation(self):
        source = self.root / "source.json"
        self.make_document().save_as_json(source)
        original = source.read_bytes()
        with patch.object(main.QFileDialog, "getOpenFileName", return_value=(str(source), "")):
            self.window.load_ocr_json_triggered()
        worker_path = self.root / "translated.json"
        worker = main.TranslationWorker(source, worker_path, self.packages[:1])
        completed = []
        worker.completed.connect(lambda success, result: completed.append((success, result)))
        with patch.object(translation.translate, "PackageTranslation", FakeTranslator):
            worker.run()
        self.assertEqual(completed, [(True, str(worker_path))])
        self.window.on_translation_complete(*completed[0])
        self.assertEqual(self.window.translation_json_path, worker_path)
        self.assertIn("de(Hello)", self.window.translation_viewer.browser.toPlainText())
        self.assertEqual(len(self.window.translation_viewer._images), 1)
        self.assertTrue(self.window.save_scanned_action.isEnabled())
        self.assertTrue(self.window.save_translated_action.isEnabled())
        output = self.root / "output.md"
        with patch.object(main.QFileDialog, "getSaveFileName", return_value=(str(output), "Markdown")):
            self.window.save_triggered("mt")
        self.assertIn("de(Hello)", output.read_text(encoding="utf-8"))
        with patch.object(main.QMessageBox, "critical"):
            self.window.on_translation_complete(False, "failure")
        self.assertEqual(self.window.translation_json_path, worker_path)
        self.assertEqual(source.read_bytes(), original)
        self.window._clear_output_stages()
        self.assertIsNone(self.window.translation_json_path)
        self.assertFalse(self.window.save_translated_action.isEnabled())

    def test_no_direct_route_shows_dialog_without_starting_worker(self):
        source = self.root / "source.json"
        self.make_document().save_as_json(source)
        self.window.ocr_json_path = source
        self.window.translation_source_combo.setCurrentIndex(
            self.window.translation_source_combo.findData("en")
        )
        self.window.translation_target_combo.setCurrentIndex(
            self.window.translation_target_combo.findData("fr")
        )
        self.window.package_registry.disabled.add(self.packages[2].package_path)
        with patch.object(QMessageBox, "warning") as warning, patch.object(main, "TranslationWorker") as worker:
            self.window.start_translation_clicked()
        warning.assert_called_once()
        self.assertIn("direct", warning.call_args.args[2])
        worker.assert_not_called()

    def test_async_translation_and_source_overwrite_guard(self):
        source = self.root / "source.json"
        self.make_document().save_as_json(source)
        original = source.read_bytes()
        with patch.object(main.QFileDialog, "getOpenFileName", return_value=(str(source), "")):
            self.window.load_ocr_json_triggered()
        self.window.translation_source_combo.setCurrentIndex(
            self.window.translation_source_combo.findData("en")
        )
        self.window.translation_target_combo.setCurrentIndex(
            self.window.translation_target_combo.findData("fr")
        )
        with patch.object(translation.translate, "PackageTranslation", FakeTranslator):
            self.window.start_translation_clicked()
            deadline = time.monotonic() + 10
            while self.window.translation_running and time.monotonic() < deadline:
                self.app.processEvents()
                time.sleep(0.01)
            self.assertFalse(self.window.translation_running)
            self.window.translation_worker.wait()
        self.assertIn("fr(Hello)", self.window.translation_viewer.browser.toPlainText())
        with patch.object(main.QFileDialog, "getSaveFileName", return_value=(str(source), "JSON Document Structure")), \
             patch.object(QMessageBox, "warning") as warning:
            self.window.save_triggered("mt")
        warning.assert_called_once()
        self.assertEqual(source.read_bytes(), original)

    def test_failed_worker_removes_incomplete_output(self):
        source = self.root / "source.json"
        self.make_document().save_as_json(source)
        output = self.root / "incomplete.json"
        output.write_text("", encoding="utf-8")
        worker = main.TranslationWorker(source, output, self.packages[:1])
        completed = []
        worker.completed.connect(lambda success, result: completed.append((success, result)))
        with patch.object(main, "translate_document", side_effect=RuntimeError("model failed")):
            worker.run()
        self.assertEqual(completed, [(False, "model failed")])
        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
