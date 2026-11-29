import json
import os
import tempfile
import urllib.request
from collections import deque
from copy import deepcopy
from pathlib import Path

from argostranslate import package, settings, translate
from docling_core.types.doc import CodeItem, FormulaItem, RichTableCell, TextItem
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QDialog, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QMessageBox,
    QPushButton, QVBoxLayout,
)


class PackageRegistry:
    def __init__(self):
        self.disabled: set[Path] = set()
        self.available = []
        self.catalog_error = None
        if settings.local_package_index.exists():
            try:
                self.load_catalog()
            except (OSError, ValueError, TypeError, KeyError) as error:
                self.catalog_error = str(error)

    def load_catalog(self):
        with settings.local_package_index.open(encoding="utf-8") as index:
            data = json.load(index)
        if not isinstance(data, list):
            raise ValueError("The Argos package index is not a list.")
        self.available = [package.AvailablePackage(entry) for entry in data]
        self.catalog_error = None

    def installed(self):
        return package.get_installed_packages()

    def enabled(self):
        return [pkg for pkg in self.installed() if Path(pkg.package_path) not in self.disabled]

def reachable_routes(packages, source: str, indirect: bool):
    queue = deque([(source, [])])
    visited = {source}
    routes = {}
    while queue:
        code, route = queue.popleft()
        for pkg in packages:
            if (
                pkg.type != "translate" or pkg.from_code != code
                or not pkg.to_code or pkg.to_code in visited
            ):
                continue
            next_route = route + [pkg]
            routes[pkg.to_code] = next_route
            visited.add(pkg.to_code)
            if indirect:
                queue.append((pkg.to_code, next_route))
    return routes


def find_route(packages, source: str, target: str, indirect: bool):
    if source == target:
        raise ValueError("Choose different source and destination languages.")
    route = reachable_routes(packages, source, indirect).get(target)
    if route is not None:
        return route
    raise ValueError(
        "No enabled direct translation package is available."
        if not indirect else "No route using enabled translation packages is available."
    )


def translate_document(document, route):
    result = deepcopy(document)
    translators = [
        translate.PackageTranslation(
            translate.Language(pkg.from_code, pkg.from_name),
            translate.Language(pkg.to_code, pkg.to_name),
            pkg,
        )
        for pkg in route
    ]
    cache = {}

    def convert(text):
        if not text or not text.strip():
            return text
        if text not in cache:
            translated = text
            for translator in translators:
                translated = translator.translate(translated)
            cache[text] = translated
        return cache[text]

    for item in result.texts:
        if isinstance(item, (CodeItem, FormulaItem)):
            continue
        item.text = convert(item.text)
        item.orig = item.text
        item.prov = []
    for table in result.tables:
        for cell in table.data.table_cells:
            if isinstance(cell, RichTableCell):
                referenced = cell.ref.resolve(result)
                if isinstance(referenced, TextItem):
                    cell.text = referenced.text
                else:
                    cell.text = convert(cell.text)
            else:
                cell.text = convert(cell.text)
    return result


class PackageOperation(QThread):
    completed = pyqtSignal(bool, str)

    def __init__(self, operation, selected=None):
        super().__init__()
        self.operation = operation
        self.selected = selected

    def run(self):
        try:
            if self.operation == "refresh":
                with urllib.request.urlopen(settings.remote_package_index, timeout=30) as response:
                    data = response.read()
                parsed = json.loads(data)
                if not isinstance(parsed, list):
                    raise ValueError("The Argos package index is not a list.")
                for entry in parsed:
                    package.AvailablePackage(entry)
                temporary_path = None
                try:
                    with tempfile.NamedTemporaryFile(
                        dir=settings.local_package_index.parent, delete=False
                    ) as output:
                        temporary_path = Path(output.name)
                        output.write(data)
                    os.replace(temporary_path, settings.local_package_index)
                finally:
                    if temporary_path is not None:
                        temporary_path.unlink(missing_ok=True)
            elif self.operation == "install":
                self.selected.install()
            elif self.operation == "uninstall":
                package.uninstall(self.selected)
            else:
                raise ValueError(f"Unknown package operation: {self.operation}")
        except Exception as error:
            self.completed.emit(False, str(error))
        else:
            self.completed.emit(True, "")


class PackageDialog(QDialog):
    changed = pyqtSignal()

    def __init__(self, registry: PackageRegistry, parent=None):
        super().__init__(parent)
        self.registry = registry
        self.worker = None
        self.setWindowTitle("Manage translation packages")
        self.resize(650, 600)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Installed packages (enabled for this session):"))
        self.installed_list = QListWidget()
        self.installed_list.itemChanged.connect(self._enabled_changed)
        layout.addWidget(self.installed_list)
        self.uninstall_button = QPushButton("Uninstall selected")
        self.uninstall_button.clicked.connect(self.uninstall)
        layout.addWidget(self.uninstall_button)
        layout.addWidget(QLabel("Available packages:"))
        self.available_list = QListWidget()
        layout.addWidget(self.available_list)
        buttons = QHBoxLayout()
        self.refresh_button = QPushButton("Refresh catalog")
        self.refresh_button.clicked.connect(lambda: self._start("refresh"))
        self.install_button = QPushButton("Download and install selected")
        self.install_button.clicked.connect(self.install)
        buttons.addWidget(self.refresh_button)
        buttons.addWidget(self.install_button)
        layout.addLayout(buttons)
        self.status = QLabel(
            f"Could not load cached catalog: {registry.catalog_error}. Refresh it to retry."
            if registry.catalog_error else "Refresh the catalog to find downloadable packages."
        )
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.populate()

    @staticmethod
    def label(pkg):
        return f"{pkg} [{pkg.type}, {pkg.package_version}]"

    def populate(self):
        self.installed_list.blockSignals(True)
        self.installed_list.clear()
        for pkg in self.registry.installed():
            item = QListWidgetItem(self.label(pkg))
            item.setData(Qt.ItemDataRole.UserRole, pkg)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(
                Qt.CheckState.Unchecked if Path(pkg.package_path) in self.registry.disabled
                else Qt.CheckState.Checked
            )
            self.installed_list.addItem(item)
        self.installed_list.blockSignals(False)
        self.available_list.clear()
        for pkg in self.registry.available:
            item = QListWidgetItem(self.label(pkg))
            item.setData(Qt.ItemDataRole.UserRole, pkg)
            self.available_list.addItem(item)

    def _enabled_changed(self, item):
        pkg = item.data(Qt.ItemDataRole.UserRole)
        path = Path(pkg.package_path)
        if item.checkState() == Qt.CheckState.Checked:
            self.registry.disabled.discard(path)
        else:
            self.registry.disabled.add(path)
        self.changed.emit()

    def install(self):
        item = self.available_list.currentItem()
        if item is None:
            QMessageBox.information(self, "Install package", "Select an available package first.")
            return
        self._start("install", item.data(Qt.ItemDataRole.UserRole))

    def uninstall(self):
        item = self.installed_list.currentItem()
        if item is None:
            QMessageBox.information(self, "Uninstall package", "Select an installed package first.")
            return
        pkg = item.data(Qt.ItemDataRole.UserRole)
        if QMessageBox.question(self, "Uninstall package", f"Uninstall {self.label(pkg)}?") != QMessageBox.StandardButton.Yes:
            return
        self._start("uninstall", pkg)

    def _start(self, operation, selected=None):
        self.installed_list.setEnabled(False)
        self.available_list.setEnabled(False)
        for button in (self.refresh_button, self.install_button, self.uninstall_button):
            button.setEnabled(False)
        self.status.setText(f"Working: {operation}...")
        self.worker = PackageOperation(operation, selected)
        self.worker.completed.connect(self._completed)
        self.worker.start()

    def _completed(self, success, message):
        operation = self.worker.operation
        selected = self.worker.selected
        if success:
            try:
                if operation == "refresh":
                    self.registry.load_catalog()
                if operation == "uninstall":
                    self.registry.disabled.discard(Path(selected.package_path))
                elif operation == "install":
                    for pkg in self.registry.installed():
                        if (
                            pkg.type == selected.type and pkg.from_code == selected.from_code
                            and pkg.to_code == selected.to_code
                            and pkg.package_version == selected.package_version
                        ):
                            self.registry.disabled.discard(Path(pkg.package_path))
                self.populate()
                self.changed.emit()
            except Exception as error:
                success, message = False, str(error)
        self.status.setText("Package operation completed." if success else f"Package operation failed: {message}")
        if not success:
            QMessageBox.critical(self, "Package operation failed", message)
        self.installed_list.setEnabled(True)
        self.available_list.setEnabled(True)
        for button in (self.refresh_button, self.install_button, self.uninstall_button):
            button.setEnabled(True)

    def reject(self):
        if self.worker is not None and self.worker.isRunning():
            self.status.setText("Wait for the package operation to finish before closing.")
            return
        super().reject()
