import subprocess
from types import SimpleNamespace

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from koeha.core.settings import MUSIC_VOCAL_VAD, SPEECH_VAD
from koeha.ui import sidebar, theme
from koeha.ui.main_window import GpuMemory, VramInfo, probe_vram_telemetry


def test_obsidian_tokens_and_shared_qss_selectors():
    expected_tokens = {
        "bg": "#0A0B0E",
        "rail": "#0C0D11",
        "topbar": "#0D0E12",
        "surface": "#111318",
        "raised": "#14171F",
        "border": "#1E222B",
        "border_strong": "#2B313E",
        "text": "#ECEEF2",
        "muted": "#768396",
        "accent": "#34D399",
        "info": "#38BDF8",
        "warning": "#FBBF24",
    }
    for key, value in expected_tokens.items():
        assert theme.TOKENS[key] == value

    for selector in [
        "QFrame#sidebar",
        "QFrame#topbar",
        "QFrame#ribbon",
        "QFrame#drawer",
        "QFrame#popover",
        "QFrame#card",
        "QFrame#inputCard",
        "QFrame#modelRow",
        "QFrame#summaryStrip",
        "QFrame#pill",
        "QFrame#banner",
        "QPushButton#primary",
        "QPushButton#stop",
        "QPushButton#ghost",
        "QPushButton#link",
        "QPushButton#nav",
        "QPushButton#segment",
        "QPushButton#chipBtn",
        "QPushButton#accentPill",
        "QPushButton#cmdBtn",
        "QPushButton#pinBtn",
        "QPushButton#varChip",
        "QLineEdit#searchInput",
        "QListWidget#promptList",
        "QListWidget#sessionList",
        "QListWidget#settingsMenu",
        "QLabel#heading",
        "QLabel#section",
        "QLabel#panelTitle",
        "QLabel#muted",
        "QLabel#warning",
        "QLabel#mono",
        "QLabel#badgeReady",
        "QLabel#badgeMuted",
        "QLabel#badgeAccent",
        "QLabel#badgeWarn",
        "QLabel#state",
        "QLabel#timer",
    ]:
        assert selector in theme.STYLE


def test_slim_obsidian_rail_widths_and_active_state(studio):
    assert sidebar.COLLAPSED == 54
    assert sidebar.EXPANDED == 164
    assert studio.sidebar.objectName() == "sidebar"
    assert studio.sidebar.width() == 164
    assert studio.nav_buttons[0].isChecked()
    studio.navigate(2)
    assert studio.nav_buttons[2].isChecked()
    assert not studio.nav_buttons[0].isChecked()


def test_topbar_breadcrumb_updates_on_navigation(studio):
    assert studio.topbar.objectName() == "topbar"
    assert studio.topbar.height() == 40
    assert studio.breadcrumb_page.text() == "Live"

    expected = ["Live", "Models", "Overlay", "Sessions", "Settings"]
    for idx, title in enumerate(expected):
        studio.navigate(idx)
        assert studio.breadcrumb_page.text() == title


def test_probe_vram_telemetry_gpu_and_cpu_fallback(monkeypatch):
    monkeypatch.setattr("koeha.ui.main_window.shutil.which", lambda _: "nvidia-smi")
    monkeypatch.setattr(
        "koeha.ui.main_window.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0,
            stdout="NVIDIA GeForce RTX 5080, 6042, 16384, 570.12\n",
        ),
    )
    info = probe_vram_telemetry()
    assert info.available is True
    assert info.label == "VRAM 5.9 / 16.0 GB ▾"
    assert len(info.gpus) == 1
    assert info.gpus[0].name == "NVIDIA GeForce RTX 5080"

    monkeypatch.setattr("koeha.ui.main_window.shutil.which", lambda _: None)
    cpu_info = probe_vram_telemetry()
    assert cpu_info.available is False
    assert cpu_info.label == "CPU mode"


def test_vram_pill_and_popover_breakdown(request, app, monkeypatch):
    # Isolate display updates before construction so a startup probe cannot overwrite test data.
    monkeypatch.setattr("koeha.ui.main_window.MainWindow.refresh_vram_telemetry", lambda self: None)
    studio = request.getfixturevalue("studio")
    gpu_info = VramInfo(
        available=True,
        label="VRAM 5.9 / 16.0 GB ▾",
        gpus=(GpuMemory(name="NVIDIA GeForce RTX 5080", used_gb=5.9, total_gb=16.0, driver="570.12"),),
    )
    studio._apply_vram_info(gpu_info)
    assert studio.vram_button.text() == "VRAM 5.9 / 16.0 GB ▾"

    studio.vram_button.click()
    app.processEvents()
    assert studio.vram_popover is not None
    assert studio.vram_popover.isVisible()
    assert studio.vram_popover.usage_badge.text() == "5.9 / 16.0 GB"
    assert "RTX 5080" in studio.vram_popover.device_label.text()
    assert studio.vram_popover.bar.isVisible()
    studio.vram_popover.hide()

    cpu_info = VramInfo(available=False, label="CPU mode")
    studio._apply_vram_info(cpu_info)
    studio.vram_button.click()
    app.processEvents()
    assert studio.vram_button.text() == "CPU mode"
    assert studio.vram_popover.usage_badge.text() == "CPU mode"
    assert not studio.vram_popover.bar.isVisible()
    studio.vram_popover.hide()


def test_vram_probe_timeout_falls_back_to_cpu_mode(monkeypatch):
    monkeypatch.setattr("koeha.ui.main_window.shutil.which", lambda _: "nvidia-smi")

    def raise_timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="nvidia-smi", timeout=2)

    monkeypatch.setattr("koeha.ui.main_window.subprocess.run", raise_timeout)
    info = probe_vram_telemetry()
    assert info.available is False
    assert info.label == "CPU mode"


def test_command_palette_search_keyboard_navigation_and_actions(studio, app, monkeypatch):
    toggled_live = []
    monkeypatch.setattr(studio, "toggle_live", lambda: toggled_live.append(True))

    studio.cmd_shortcut.activated.emit()
    app.processEvents()
    palette = studio.command_palette
    assert palette is not None
    assert palette.isVisible()
    assert palette.frame.objectName() == "popover"
    assert palette.search_input.objectName() == "searchInput"

    first_item = palette.action_list.item(0)
    first_row = palette.action_list.itemWidget(first_item)
    assert first_row is not None
    assert first_row.height() >= first_row.sizeHint().height()

    # Keyboard Up/Down and Escape
    assert palette.action_list.currentRow() == 0
    QTest.keyClick(palette.search_input, Qt.Key.Key_Down)
    assert palette.action_list.currentRow() == 1
    QTest.keyClick(palette.search_input, Qt.Key.Key_Up)
    assert palette.action_list.currentRow() == 0
    QTest.keyClick(palette.search_input, Qt.Key.Key_Escape)
    app.processEvents()
    assert not palette.isVisible()

    # Search + Enter executes Start/Stop Live
    studio.cmd_button.click()
    app.processEvents()
    palette = studio.command_palette
    palette.search_input.setText("Start Live")
    app.processEvents()
    assert len(palette.visible_actions()) >= 1
    QTest.keyClick(palette.search_input, Qt.Key.Key_Return)
    app.processEvents()
    assert toggled_live == [True]
    assert not palette.isVisible()

    # Switch Voice Mode via palette
    studio.open_command_palette()
    app.processEvents()
    palette = studio.command_palette
    palette.search_input.setText("Music / Vocal")
    app.processEvents()
    QTest.keyClick(palette.search_input, Qt.Key.Key_Return)
    app.processEvents()
    assert studio.vad_profile.currentData() == MUSIC_VOCAL_VAD

    studio.open_command_palette()
    app.processEvents()
    palette = studio.command_palette
    palette.search_input.setText("Speech")
    app.processEvents()
    QTest.keyClick(palette.search_input, Qt.Key.Key_Return)
    app.processEvents()
    assert studio.vad_profile.currentData() == SPEECH_VAD

    # Navigate to Models via palette
    studio.open_command_palette()
    app.processEvents()
    palette = studio.command_palette
    palette.search_input.setText("Go to Models")
    app.processEvents()
    QTest.keyClick(palette.search_input, Qt.Key.Key_Return)
    app.processEvents()
    assert studio.pages.currentIndex() == 1
    assert studio.breadcrumb_page.text() == "Models"

    # Toggle Overlay via palette
    assert not studio.overlay.isVisible()
    studio.open_command_palette()
    app.processEvents()
    palette = studio.command_palette
    palette.search_input.setText("Floating Subtitle Overlay")
    app.processEvents()
    QTest.keyClick(palette.search_input, Qt.Key.Key_Return)
    app.processEvents()
    assert studio.overlay.isVisible()
    studio.overlay.hide()

    # Direct switch to a saved prompt profile
    selections = []
    monkeypatch.setattr(studio.controller, "select_translation_style", lambda p: selections.append(p.id))
    studio.open_command_palette()
    app.processEvents()
    palette = studio.command_palette
    palette.search_input.setText("Concise subtitles")
    app.processEvents()
    QTest.keyClick(palette.search_input, Qt.Key.Key_Return)
    app.processEvents()
    assert studio.prompt_style.currentData() == "subtitles"
    assert selections == ["subtitles"]
