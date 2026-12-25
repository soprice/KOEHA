"""Non-blocking update checks and user-confirmed installation."""
import threading

import httpx
from PySide6.QtCore import Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QMessageBox, QProgressDialog, QVBoxLayout, QWidget

from koeha import __version__
from koeha.core import updates
from koeha.core.i18n import tr
from koeha.ui.components import button, label

CHECK_INTERVAL_MS = 6 * 60 * 60 * 1000


class UpdatePanel(QWidget):
    available = Signal(str)
    checked = Signal(object, str)
    progress = Signal(int)
    downloaded = Signal(object, str)
    install_requested = Signal(object, object)

    def __init__(self, root, automatic, busy):
        super().__init__()
        self.folder = root / "updates"
        self.busy = busy
        self.release = None
        self.closing = False
        self.cancel = threading.Event()
        self.dialog = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 10, 0, 0)
        layout.setSpacing(10)
        layout.addWidget(label("App updates", "panelTitle"))
        layout.addWidget(label(tr("Current version  {version}").format(version=__version__), "muted"))
        self.automatic = QCheckBox(tr("Check GitHub for updates automatically"))
        self.automatic.setChecked(automatic is True)
        self.automatic.setVisible(updates.desktop_target() is not None)
        layout.addWidget(self.automatic)
        self.status = label("Only stable releases are offered.", "muted")
        layout.addWidget(self.status)
        actions = QHBoxLayout()
        self.check_button = button("Check for updates", self.check, "ghost")
        self.install_button = button("Update and restart", self.request_update, "primary")
        self.notes = button("Release notes", self.open_notes, "link")
        self.install_button.hide()
        self.notes.hide()
        for action in (self.check_button, self.install_button, self.notes):
            action.setCursor(Qt.CursorShape.PointingHandCursor)
            actions.addWidget(action)
        actions.addStretch()
        layout.addLayout(actions)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._scheduled_check)
        self.checked.connect(self._checked)
        self.progress.connect(self._progress)
        self.downloaded.connect(self._downloaded)

    def start_automatic_checks(self):
        if updates.desktop_target() is not None:
            self.automatic.toggled.connect(self._reschedule)
            self._reschedule(self.automatic.isChecked())

    def _reschedule(self, enabled):
        if enabled and not self.closing:
            self.timer.start(2500)
        else:
            self.timer.stop()

    def _scheduled_check(self):
        self.timer.setInterval(CHECK_INTERVAL_MS)
        if self.automatic.isChecked():
            self.check()

    def shutdown(self):
        self.closing = True
        self.timer.stop()
        self.cancel.set()

    def check(self):
        if self.closing or not self.check_button.isEnabled() or self.dialog is not None:
            return
        self.check_button.setEnabled(False)
        self.install_button.setEnabled(False)
        self.status.setText(tr("Checking for updates…"))

        def work():
            try:
                result = updates.check_for_update(), ""
            except (httpx.HTTPError, ValueError, OSError, updates.UpdateError):
                result = None, "Could not check for updates. Try again later."
            if not self.closing:
                self.checked.emit(*result)

        threading.Thread(target=work, name="koeha-update-check", daemon=True).start()

    def _checked(self, release, error):
        if self.closing:
            return
        self.check_button.setEnabled(True)
        self.install_button.setEnabled(True)
        self.release = release
        self.install_button.setVisible(bool(release and updates.desktop_target()))
        self.notes.setVisible(bool(release))
        if release:
            text = tr("Version {version} is available ({size:.1f} MB).").format(
                version=release.version, size=release.size / 1_000_000)
        else:
            text = tr(error or "No newer stable release is available.")
        self.status.setText(text)
        self.available.emit(release.version if release else "")

    def open_notes(self):
        if self.release:
            QDesktopServices.openUrl(QUrl(f"{updates.RELEASES}/tag/v{self.release.version}"))

    def request_update(self):
        release = self.release
        if (not release or self.closing or self.dialog is not None or not self.check_button.isEnabled()
                or updates.desktop_target() is None):
            return
        if self.busy():
            QMessageBox.information(self, tr("App updates"), tr("Stop Live and wait for setup to finish first."))
            return
        message = tr("Download and install KOEHA {version}? The app will restart. Save any edits first. "
                     "Your settings, models and history will be kept.").format(version=release.version)
        self.check_button.setEnabled(False)
        if QMessageBox.question(self, tr("App updates"), message,
                                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            self.check_button.setEnabled(True)
            return
        self.cancel.clear()
        self.dialog = QProgressDialog(tr("Downloading and verifying the update…"), tr("Cancel"), 0, 100, self)
        self.dialog.setWindowTitle(tr("App updates"))
        self.dialog.setWindowModality(Qt.WindowModality.ApplicationModal)
        self.dialog.setAutoClose(False)
        self.dialog.setAutoReset(False)
        self.dialog.canceled.connect(self.cancel.set)
        self.dialog.setValue(0)
        self.dialog.show()

        def work():
            try:
                path = updates.download_update(release, self.folder,
                                               lambda n, total: self.progress.emit(n * 100 // total),
                                               self.cancel.is_set)
                result = path, ""
            except InterruptedError:
                result = None, "Update cancelled."
            except (httpx.HTTPError, OSError, updates.UpdateError):
                result = None, "Could not download or verify the update. Please try again."
            if not self.closing:
                self.downloaded.emit(*result)

        threading.Thread(target=work, name="koeha-update-download", daemon=True).start()

    def _progress(self, value):
        if self.dialog is not None and not self.cancel.is_set():
            self.dialog.setValue(value)

    def _downloaded(self, path, error):
        self.dialog.reset()
        self.dialog.deleteLater()
        self.dialog = None
        self.check_button.setEnabled(True)
        if self.closing:
            return
        if self.cancel.is_set():
            self.status.setText(tr("Update cancelled."))
        elif error:
            self.status.setText(tr(error))
            QMessageBox.warning(self, tr("App updates"), tr(error))
        else:
            self.install_requested.emit(self.release, path)
