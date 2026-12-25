"""Application shell: window frame, topbar, navigation, banner, activity bar and close handling.

Each page lives in its feature package as a MainWindow mixin.
"""
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path

from PySide6.QtCore import QPoint, Qt, QTimer, Signal
from PySide6.QtGui import QCloseEvent, QIcon, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from koeha.core import updates
from koeha.core.i18n import tr
from koeha.history.page import SessionsPage
from koeha.live.page import BUSY_PHASES, TIMED_PHASES, LivePage
from koeha.models.page import ModelsPage
from koeha.overlay.captions import Overlay
from koeha.overlay.page import OverlayPage
from koeha.preferences.page import SettingsPage
from koeha.translation.controls import TranslationControls
from koeha.ui.command_palette import CommandPalette, build_window_actions
from koeha.ui.components import (
    Banner,
    label,
    scroll,
)
from koeha.ui.icons import icon
from koeha.ui.motion import MEDIUM, fade_in, set_progress
from koeha.ui.sidebar import Sidebar


@dataclass(frozen=True)
class GpuMemory:
    name: str
    used_gb: float
    total_gb: float
    driver: str = ""


@dataclass(frozen=True)
class VramInfo:
    available: bool
    label: str
    gpus: tuple[GpuMemory, ...] = ()


def probe_vram_telemetry() -> VramInfo:
    """Query lightweight NVIDIA VRAM telemetry via nvidia-smi without importing heavy ML libs."""
    nvidia = shutil.which("nvidia-smi")
    if not nvidia:
        return VramInfo(available=False, label=tr("CPU mode"))
    try:
        probe = subprocess.run(
            [nvidia, "--query-gpu=name,memory.used,memory.total,driver_version", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=2,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.TimeoutExpired):
        return VramInfo(available=False, label=tr("CPU mode"))
    if probe.returncode != 0 or not probe.stdout.strip():
        return VramInfo(available=False, label=tr("CPU mode"))

    gpus = []
    for line in probe.stdout.strip().splitlines():
        parts = [part.strip() for part in line.rsplit(",", 3)]
        if len(parts) != 4:
            continue
        name, used_mib, total_mib, driver = parts
        try:
            used_gb = float(used_mib) / 1024.0
            total_gb = float(total_mib) / 1024.0
        except ValueError:
            continue
        gpus.append(GpuMemory(name=name, used_gb=used_gb, total_gb=total_gb, driver=driver))

    if not gpus:
        return VramInfo(available=False, label=tr("CPU mode"))
    primary = gpus[0]
    return VramInfo(
        available=True,
        label=f"VRAM {primary.used_gb:.1f} / {primary.total_gb:.1f} GB ▾",
        gpus=tuple(gpus),
    )


class VramPopover(QFrame):
    """Lightweight frameless popover displaying GPU VRAM breakdown and active stack summary."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowFlags(
            Qt.WindowType.Popup
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.NoDropShadowWindowHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        self.card = QFrame(self)
        self.card.setObjectName("popover")
        self.card.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.card.setFixedWidth(310)
        outer.addWidget(self.card)

        self.body = QVBoxLayout(self.card)
        self.body.setContentsMargins(14, 12, 14, 12)
        self.body.setSpacing(8)

        header = QHBoxLayout()
        title = QLabel(tr("GPU VRAM Breakdown"))
        title.setObjectName("panelTitle")
        header.addWidget(title, 1)
        self.usage_badge = QLabel("CPU mode")
        self.usage_badge.setObjectName("badgeMuted")
        header.addWidget(self.usage_badge)
        self.body.addLayout(header)

        self.bar = QProgressBar()
        self.bar.setObjectName("meter")
        self.bar.setRange(0, 1000)
        self.bar.setValue(0)
        self.bar.setTextVisible(False)
        self.body.addWidget(self.bar)

        self.device_label = QLabel()
        self.device_label.setObjectName("mono")
        self.device_label.setWordWrap(True)
        self.body.addWidget(self.device_label)

        self.stack_label = QLabel()
        self.stack_label.setObjectName("muted")
        self.stack_label.setWordWrap(True)
        self.body.addWidget(self.stack_label)

        footer = QHBoxLayout()
        note = QLabel(tr("VRAM is released automatically on Stop."))
        note.setObjectName("caption")
        note.setWordWrap(True)
        footer.addWidget(note, 1)
        self.refresh_button = QPushButton(tr("Refresh"))
        self.refresh_button.setObjectName("ghost")
        self.refresh_button.setIcon(icon("refresh", "#A9B4C4", size=14))
        self.refresh_button.setCursor(Qt.CursorShape.PointingHandCursor)
        footer.addWidget(self.refresh_button)
        self.body.addLayout(footer)

    def update_info(self, info: VramInfo, stack_lines: list[str] | None = None) -> None:
        if info.available and info.gpus:
            primary = info.gpus[0]
            pct = round((primary.used_gb / max(primary.total_gb, 0.1)) * 1000)
            self.bar.setValue(max(0, min(1000, pct)))
            self.bar.show()
            self.usage_badge.setText(f"{primary.used_gb:.1f} / {primary.total_gb:.1f} GB")
            self.usage_badge.setObjectName("badgeReady")
            details = [f"{gpu.name} · {gpu.used_gb:.1f}/{gpu.total_gb:.1f} GB"
                       + (f" · Driver {gpu.driver}" if gpu.driver else "")
                       for gpu in info.gpus]
            self.device_label.setText("\n".join(details))
        else:
            self.bar.hide()
            self.usage_badge.setText(tr("CPU mode"))
            self.usage_badge.setObjectName("badgeMuted")
            self.device_label.setText(tr("No NVIDIA GPU detected; running in CPU / DirectML mode."))
        self.usage_badge.style().unpolish(self.usage_badge)
        self.usage_badge.style().polish(self.usage_badge)
        self.stack_label.setText("\n".join(stack_lines) if stack_lines else "")
        self.stack_label.setVisible(bool(stack_lines))
        self.adjustSize()


class MainWindow(LivePage, ModelsPage, OverlayPage, SessionsPage, TranslationControls, SettingsPage, QMainWindow):
    vram_ready = Signal(object)

    def __init__(self, controller):
        super().__init__()
        self.controller = controller
        self.active = False
        self.pending_close = set()
        self.activity_jobs = set()
        self.phase = "READY"
        self.status_text = "Ready"
        self.phase_started = time.monotonic()
        self.elapsed_timer = QTimer(self)
        self.elapsed_timer.setInterval(1000)
        self.elapsed_timer.timeout.connect(self.show_elapsed)
        self.overlay = Overlay(controller.settings)
        self.overlay_save_timer = QTimer(self)
        self.overlay_save_timer.setSingleShot(True)
        self.overlay_save_timer.setInterval(350)
        self.overlay_save_timer.timeout.connect(self.save_overlay_style)
        self.lines = {}
        self.stability = {}
        self.model_controls = {}
        self.model_panels = {}
        self.page_scrolls = []
        self._closing = False
        self._vram_probing = False
        self._vram_info = VramInfo(available=False, label=tr("CPU mode"))
        self.vram_popover = None
        self.command_palette = None
        self.setWindowTitle("KOEHA — Live Speech & Translation Studio")
        self.setWindowIcon(QIcon(str(Path(__file__).parent / "assets/koeha.ico")))
        self.setMinimumSize(920, 650)
        target_w, target_h = 1220, 840
        screen = QApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            target_w = min(target_w, max(920, avail.width() - 64))
            target_h = min(target_h, max(650, avail.height() - 64))
        self.resize(target_w, target_h)
        container = QWidget()
        root = QHBoxLayout(container)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        self.sidebar = Sidebar(
            [("Live", "live"), ("Models", "intelligence"), ("Overlay", "overlay"), ("Sessions", "history")],
            [("Settings", "settings")],
            collapsed=controller.settings.sidebar_collapsed)
        self.sidebar.navigated.connect(self.navigate)
        self.sidebar.collapsedChanged.connect(self.remember_sidebar)
        self.nav_buttons = self.sidebar.buttons
        self.pages = QStackedWidget()
        root.addWidget(self.sidebar)
        main = QWidget()
        main.setObjectName("workspace")
        main_layout = QVBoxLayout(main)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)
        self.topbar = self._build_topbar()
        main_layout.addWidget(self.topbar)
        # One thin bar for any background work, so progress is visible from every page.
        self.activity = QProgressBar()
        self.activity.setObjectName("activity")
        self.activity.setTextVisible(False)
        self.activity.setFixedHeight(3)
        self.activity.setAccessibleName(tr("Background activity"))
        self.activity.hide()
        main_layout.addWidget(self.activity)
        self.banner = Banner()
        main_layout.addWidget(self.banner)
        main_layout.addWidget(self.pages)
        root.addWidget(main, 1)
        self.setCentralWidget(container)
        for builder in [self.build_live, self.build_models, self.build_overlay, self.build_sessions]:
            area = scroll(builder())
            self.page_scrolls.append(area)
            self.pages.addWidget(area)
        # Settings categories scroll internally, keeping their navigation and Save action visible.
        self.pages.addWidget(self.build_settings())
        self.statusBar().showMessage(tr("Ready"))
        self.shortcut = QShortcut(QKeySequence("Ctrl+Return"), self)
        self.shortcut.activated.connect(self.toggle_live)
        # Keyboard toggles are instant: an action repeated often should never wait for motion.
        self.sidebar_shortcut = QShortcut(QKeySequence("Ctrl+B"), self)
        self.sidebar_shortcut.activated.connect(lambda: self.sidebar.set_collapsed(not self.sidebar.collapsed))
        self.cmd_shortcut = QShortcut(QKeySequence("Ctrl+K"), self)
        self.cmd_shortcut.activated.connect(self.open_command_palette)
        self.vram_ready.connect(self._apply_vram_info)
        controller.caption.connect(self.on_caption)
        controller.running.connect(self.on_running)
        controller.running.connect(lambda _: self.refresh_vram_telemetry())
        controller.status.connect(self.on_status)
        controller.error.connect(self.show_error)
        controller.level.connect(self.on_level)
        controller.finished.connect(self.refresh_sessions)
        controller.models_changed.connect(self.refresh_models)
        controller.preparing.connect(self.on_preparing)
        controller.progress.connect(self.on_progress)
        controller.engine_busy.connect(self.on_engine_activity)
        self.navigate(0)
        self.refresh_models()
        self.refresh_sessions()
        self.refresh_devices()
        self.refresh_vram_telemetry()
        if controller.settings_warning:
            self.show_error(controller.settings_warning)
        self.set_layout(controller.settings.transcript_layout)
        self.level_widget.hide()
        self.render_empty_states()

    def _build_topbar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("topbar")
        bar.setFixedHeight(40)
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(16, 0, 16, 0)
        layout.setSpacing(8)

        brand = QLabel("KOEHA")
        brand.setStyleSheet("font-size:12px; font-weight:700; letter-spacing:0.9px; color:#ECEEF2;")
        sep = QLabel("/")
        sep.setObjectName("muted")
        self.breadcrumb_page = QLabel(tr("Live"))
        self.breadcrumb_page.setStyleSheet("font-size:12px; font-weight:500; color:#A9B4C4;")
        layout.addWidget(brand)
        layout.addWidget(sep)
        layout.addWidget(self.breadcrumb_page)
        layout.addSpacing(8)

        self.vram_button = QPushButton(tr("CPU mode"))
        self.vram_button.setObjectName("chipBtn")
        self.vram_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.vram_button.setToolTip(tr("Inspect GPU VRAM telemetry"))
        self.vram_button.setAccessibleName(tr("GPU VRAM telemetry"))
        self.vram_button.clicked.connect(self.toggle_vram_popover)
        layout.addWidget(self.vram_button)

        layout.addStretch()

        self.update_button = QPushButton()
        self.update_button.setObjectName("primary")
        self.update_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.update_button.hide()
        layout.addWidget(self.update_button)

        self.cmd_button = QPushButton("Ctrl+K")
        self.cmd_button.setObjectName("cmdBtn")
        self.cmd_button.setIcon(icon("search", "#A9B4C4", size=13))
        self.cmd_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.cmd_button.setToolTip(tr("Open Command Palette (Ctrl+K)"))
        self.cmd_button.setAccessibleName(tr("Command Palette"))
        self.cmd_button.clicked.connect(self.open_command_palette)
        layout.addWidget(self.cmd_button)
        return bar

    def update_busy(self):
        session = self.controller.thread
        return self.active or bool(self.controller.jobs) or (session is not None and session.is_alive())

    def show_update_available(self, version):
        self.update_button.setText(tr("Update to {version}").format(version=version))
        self.update_button.setVisible(bool(version and updates.desktop_target()))

    def install_update(self, release, installer):
        if self._closing:
            return
        if self.update_busy():
            self.show_error("Stop Live and wait for setup to finish first.")
            return
        if self.overlay_save_timer.isActive() and not self.save_overlay_style():
            return
        try:
            updates.launch_update(release, installer)
        except (OSError, updates.UpdateError):
            self.show_error("Could not verify or start the installer. Please try again.")
            return
        self.close()

    def refresh_vram_telemetry(self):
        if self._closing or self._vram_probing:
            return
        self._vram_probing = True

        def work():
            try:
                info = probe_vram_telemetry()
            except Exception:
                info = VramInfo(available=False, label=tr("CPU mode"))
            try:
                if not self._closing:
                    self.vram_ready.emit(info)
            except RuntimeError:
                pass

        threading.Thread(target=work, name="koeha-vram-probe", daemon=True).start()

    def _apply_vram_info(self, info: VramInfo):
        self._vram_probing = False
        self._vram_info = info
        self.vram_button.setText(info.label)
        if self.vram_popover is not None and self.vram_popover.isVisible():
            self.vram_popover.update_info(info, self._active_stack_lines())

    def _active_stack_lines(self) -> list[str]:
        lines = []
        if hasattr(self, "model"):
            lines.append(f"ASR · {self.model.currentText()}")
        if hasattr(self, "vad_profile"):
            lines.append(f"Voice · {self.vad_profile.currentText()}")
        if hasattr(self, "target") and self.target.currentData() != "off":
            provider = self.provider.currentText() if hasattr(self, "provider") else ""
            lines.append(f"Translate · {provider} → {self.target.currentText()}")
        return lines

    def toggle_vram_popover(self):
        if self.vram_popover is None:
            self.vram_popover = VramPopover(self)
            self.vram_popover.refresh_button.clicked.connect(self.refresh_vram_telemetry)
        if self.vram_popover.isVisible():
            self.vram_popover.hide()
            return
        self.vram_popover.update_info(self._vram_info, self._active_stack_lines())
        anchor = self.vram_button.mapToGlobal(QPoint(0, self.vram_button.height() + 6))
        self.vram_popover.move(anchor)
        self.vram_popover.show()
        self.refresh_vram_telemetry()

    def open_command_palette(self):
        if self.command_palette is not None:
            self.command_palette.close()
        palette = CommandPalette(build_window_actions(self), parent=self)
        self.command_palette = palette
        palette.open()

    def page(self, title, subtitle):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(20, 14, 20, 16)
        layout.setSpacing(10)
        layout.addWidget(label(title, "heading"))
        layout.addWidget(label(subtitle, "muted"))
        layout.addSpacing(2)
        return page, layout

    def navigate(self, index):
        changed = index != self.pages.currentIndex()
        self.pages.setCurrentIndex(index)
        if changed:
            # Page switches happen often, so the fade is short and starts half-visible.
            fade_in(self.pages.currentWidget(), start=.5)
        self.sidebar.select(index)
        if hasattr(self, "breadcrumb_page") and 0 <= index < len(self.sidebar.items):
            self.breadcrumb_page.setText(tr(self.sidebar.items[index][0]))

    def remember_sidebar(self, collapsed):
        self.remember(sidebar_collapsed=collapsed)
        self._apply_responsive_layouts()

    def _apply_responsive_layouts(self):
        if hasattr(self, "update_live_responsive"):
            self.update_live_responsive()
        if hasattr(self, "overlay_editor") and hasattr(self.overlay_editor, "apply_responsive_width"):
            self.overlay_editor.apply_responsive_width(max(0, self.workspace_width() - 48))

    def remember(self, **patch):
        """Persist a view preference without touching unsaved edits on the Settings page."""
        self.controller.settings = replace(self.controller.settings, **patch)
        try:
            self.controller.save(self.controller.settings)
        except Exception as error:
            self.show_error(str(error))

    def update_activity(self):
        busy = self.phase in BUSY_PHASES or bool(self.activity_jobs)
        if busy:
            set_progress(self.activity, None)
        if busy and self.activity.isHidden():
            self.activity.show()
            fade_in(self.activity)
        elif not busy:
            self.activity.hide()
        if self.phase in TIMED_PHASES:
            self.elapsed_timer.start()
        else:
            self.elapsed_timer.stop()

    def show_error(self, message, *, action_text=None, action=None):
        self.banner.setText(tr(message))
        if action_text and action:
            self.banner.setAction(action_text, action)
        elif message == "Download the selected built-in translation model in Models before starting.":
            model_id = self.controller.settings.translation_model.strip() or None
            self.banner.setAction("Go to Models", lambda mid=model_id: self.show_model_download(mid))
        elif message == "Download the selected recognition model in Models before starting.":
            model_id = self.model.currentData() if hasattr(self, "model") else None
            self.banner.setAction("Go to Models", lambda mid=model_id: self.show_model_download(mid))
        else:
            self.banner.clearAction()
        if self.banner.isHidden():
            self.banner.show()
            fade_in(self.banner, MEDIUM)

    def close_when(self, signal_name):
        if signal_name not in self.pending_close:
            self.pending_close.add(signal_name)
            getattr(self.controller, signal_name).connect(self.close)

    def closeEvent(self, event: QCloseEvent):
        if self.overlay_save_timer.isActive() and not self.save_overlay_style():
            event.ignore()
            return
        # Background work must stop first; close again automatically once it reports completion.
        if self.active:
            self.controller.stop()
            self.on_status("Finishing session before closing")
            self.close_when("finished")
            event.ignore()
            return
        if self.controller.jobs:
            self.controller.shutdown()
            self.on_status("Cancelling model setup; KOEHA closes when it stops")
            self.close_when("models_changed")
            event.ignore()
            return
        self._closing = True
        self.updates_panel.shutdown()
        if self.vram_popover is not None:
            self.vram_popover.close()
        if self.command_palette is not None:
            self.command_palette.close()
        self.overlay.close()
        super().closeEvent(event)

    def resizeEvent(self, event):
        # Narrow windows drop secondary detail first: the level meter, then the setup recap.
        if hasattr(self, "level_widget"):
            self.level_widget.setVisible(self.active and self.workspace_width() >= 860)
        self._apply_responsive_layouts()
        super().resizeEvent(event)

    def workspace_width(self):
        return self.width() - self.sidebar.width()

    def showEvent(self, event):
        super().showEvent(event)
        self._apply_responsive_layouts()
        # Split the transcript evenly once real sizes are known; later resizes keep the halves equal.
        if not getattr(self, "transcripts_balanced", False):
            self.transcripts_balanced = True
            QTimer.singleShot(0, lambda: self.transcripts.setSizes([10000, 10000]))


def run_ui(screenshot=None):
    from koeha.app.controller import Controller
    from koeha.core import i18n
    from koeha.ui import theme
    app = QApplication.instance() or QApplication([])
    app.setApplicationName("KOEHA")
    app.setOrganizationName("KOEHA")
    theme.apply(app)
    controller = Controller()
    i18n.LANGUAGE = controller.settings.ui_language
    window = MainWindow(controller)
    window.show()
    if not screenshot:
        window.updates_panel.start_automatic_checks()
    if screenshot:
        def capture():
            screenshot.parent.mkdir(parents=True, exist_ok=True)
            if not window.grab().save(str(screenshot)):
                raise RuntimeError("Could not save screenshot")
            app.quit()
        QTimer.singleShot(1200, capture)
    return app.exec()
