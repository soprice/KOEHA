import os
from dataclasses import replace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage
from PySide6.QtTest import QSignalSpy

from koeha.core.settings import Settings
from koeha.overlay.captions import CaptionCanvas, Overlay
from koeha.overlay.color_control import ColorControl
from koeha.overlay.playback import OverlayView


def wait_for_timer(timer):
    """Let a pending preview render or settings save run before checking its result."""
    if timer.isActive():
        assert QSignalSpy(timer.timeout).wait(2000), "Overlay timer did not fire"


def count_green(image):
    return sum(image.pixelColor(x, y).green() > 180 and image.pixelColor(x, y).red() < 60
               for y in range(image.height()) for x in range(image.width()))


def test_outline_draws_a_real_colored_stroke(app):
    style = replace(Settings(), source_text_color="#ff0000", source_outline_color="#00ff00",
                    text_outline_enabled=True, text_outline_width=6, text_size=48,
                    panel_opacity=0, frame_width=0, text_shadow=False)
    canvas = CaptionCanvas(style)
    canvas.resize(300, 120)
    canvas.set_caption("TEST")
    outlined = canvas.grab().toImage()
    assert count_green(outlined) > 100
    canvas.apply_settings(replace(style, text_outline_enabled=False))
    assert count_green(canvas.grab().toImage()) == 0
    canvas.close()


def test_color_control_rejects_bad_input_without_changing_style(app):
    color = ColorControl("Original text color")
    changed = []
    color.colorChanged.connect(changed.append)
    color.set_color("#112233")
    color.edit.setText("broken")
    color.edit.editingFinished.emit()
    assert color.edit.text() == "#112233".upper()
    assert changed == []
    color.edit.setText("#80123456")
    color.edit.editingFinished.emit()
    assert changed == ["#80123456"]
    color.close()


def test_legacy_settings_receive_style_defaults_and_invalid_color_is_not_saved(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text('{"mode":"chunk","language":"ja","overlay_timing":"immediate","overlay_delay_seconds":2.0}')
    settings = Settings.load(path)
    assert settings.text_size == 26 and settings.mode == "chunk"
    assert settings.overlay_timing == "smart_dual" and settings.overlay_delay_seconds == 0.0
    assert settings.overlay_live_mode == "full" and settings.overlay_fit_width is True

    delayed_path = tmp_path / "delayed.json"
    delayed_path.write_text('{"overlay_timing":"delayed","overlay_delay_seconds":3.5}')
    delayed = Settings.load(delayed_path)
    assert delayed.overlay_timing == "committed" and delayed.overlay_delay_seconds == 3.5

    with pytest.raises(ValueError, match="Invalid caption color"):
        replace(settings, frame_color="invalid").save(path)
    assert Settings.load(path).mode == "chunk"


def test_floasub_settings_validate_ranges():
    with pytest.raises(ValueError, match="live preview mode"):
        replace(Settings(), overlay_live_mode="bad").validate()
    with pytest.raises(ValueError, match="wait limit"):
        replace(Settings(), overlay_wait_seconds=20).validate()
    with pytest.raises(ValueError, match="minimum reading time"):
        replace(Settings(), overlay_min_display_seconds=0.1).validate()
    with pytest.raises(ValueError, match="max width"):
        replace(Settings(), overlay_max_width=200).validate()


def test_long_multilingual_caption_increases_height_without_losing_text(app):
    canvas = CaptionCanvas(Settings(text_size=40))
    original = "こんにちは。今日はどこに行きますか。" * 4
    translated = "วันนี้เราจะเดินทางไปที่ไหนกันดี" * 4
    canvas.set_caption(original, translated)
    assert canvas.heightForWidth(300) > canvas.heightForWidth(900)
    assert canvas.original == original and canvas.translation == translated
    canvas.close()


def test_color_dialog_cancel_restores_the_previous_color(app, monkeypatch):
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtWidgets import QColorDialog
    class TestDialog(QColorDialog):
        def __init__(self, *args):
            super().__init__(*args)
            self.setOption(QColorDialog.ColorDialogOption.DontUseNativeDialog)
    monkeypatch.setattr("koeha.overlay.color_control.QColorDialog", TestDialog)
    color = ColorControl("Translation text color")
    color.set_color("#123456")
    changes = []
    color.colorChanged.connect(changes.append)
    color._pick()
    from PySide6.QtGui import QColor
    color._dialog.setCurrentColor(QColor("#abcdef"))
    color._dialog.reject()
    app.processEvents()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    assert changes[-1] == "#123456".upper()
    assert color.edit.text() == "#123456".upper()
    color.close()


def test_style_autosave_preserves_other_settings_and_reopens(studio):
    from koeha.app.controller import Controller
    from koeha.ui.main_window import MainWindow
    editor = studio.overlay_editor
    studio.model.setCurrentIndex(studio.model.findData("whisper-large-v3"))
    editor.colors["source_text_color"].edit.setText("#ffdd44")
    editor.colors["source_text_color"].edit.editingFinished.emit()
    editor.checks["text_outline_enabled"].setChecked(True)
    editor.sliders["text_outline_width"][0].setValue(35)
    wait_for_timer(studio.overlay_save_timer)
    stored = Settings.load(studio.controller.root / "settings.json")
    assert stored.source_text_color == "#FFDD44"
    assert stored.text_outline_width == 3.5
    assert stored.model == "qwen3-asr"
    assert studio.overlay.canvas.settings.source_text_color == stored.source_text_color
    reopened = MainWindow(Controller())
    assert reopened.overlay_editor.settings.source_text_color == "#FFDD44"
    assert reopened.overlay.canvas.settings.text_outline_enabled
    reopened.close()


def test_reset_and_presets_update_preview_and_floating_captions(studio):
    editor = studio.overlay_editor
    editor.apply_preset("bare")
    wait_for_timer(editor.render_timer)
    assert studio.overlay.canvas.settings.panel_opacity == 0
    assert editor.preview.settings.text_outline_enabled
    editor.reset()
    wait_for_timer(editor.render_timer)
    assert editor.preview.settings.source_text_color == Settings().source_text_color
    assert studio.overlay.canvas.settings.panel_opacity == Settings().panel_opacity


def test_undoing_an_edit_restores_the_preset_selection(studio):
    editor = studio.overlay_editor
    editor.apply_preset("opaque")
    editor.edit("corner_radius", 9)
    assert editor.settings.subtitle_style == "custom"
    editor.edit("corner_radius", 3)
    assert editor.settings.subtitle_style == "opaque"
    assert editor.presets["opaque"].isChecked()


def test_committing_an_unchanged_color_emits_nothing(app):
    color = ColorControl("Background color")
    color.set_color("#112233")
    changed = []
    color.colorChanged.connect(changed.append)
    color.edit.setText("#112233")
    color.edit.editingFinished.emit()
    assert changed == []
    assert color.edit.text() == "#112233"
    color.close()


def test_caption_canvas_renders_four_part_view_and_snug_content_width(app):
    canvas = CaptionCanvas(Settings(text_size=26, overlay_fit_width=True, overlay_max_width=900))
    canvas.set_view(OverlayView(original="確定", translation="เสร็จแล้ว"))
    two_line_h = canvas.heightForWidth(600)
    short_w = canvas.content_width(900)

    canvas.set_view(OverlayView(
        original="確定文",
        translation="ประโยคที่แปลแล้วเสร็จสมบูรณ์",
        live_original="限界上と偽物も全部あの。",
        live_stable="限界上と",
        live_translation="เหนือขีดจำกัดและของปลอมทั้งหมด",
    ))
    four_line_h = canvas.heightForWidth(600)
    assert four_line_h > two_line_h
    assert short_w < canvas.content_width(900) <= 900

    canvas.set_view(OverlayView(idle_hidden=True))
    assert canvas._build_entries() == ([], [])
    canvas.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)
    canvas.resize(400, 100)
    surface = QImage(400, 100, QImage.Format.Format_ARGB32)
    surface.fill(Qt.GlobalColor.transparent)
    canvas.render(surface)
    assert surface.pixelColor(200, 50).alpha() == 0
    canvas.close()


def test_overlay_toolbar_cycles_live_mode_locks_click_through_and_hides(app):
    overlay = Overlay(Settings(overlay_live_mode="full", overlay_fit_width=True, overlay_max_width=800))
    patches, hidden = [], []
    overlay.settingChanged.connect(patches.append)
    overlay.hideRequested.connect(lambda: hidden.append(True))

    overlay.show()
    app.processEvents()
    overlay.set_view(OverlayView(original="Hi", translation="สวัสดี"))
    app.processEvents()
    assert overlay.width() < 800

    overlay.live_cycle_btn.click()
    assert patches[-1] == {"overlay_live_mode": "raw"}
    overlay.apply_settings(replace(overlay.settings, overlay_live_mode="raw"))
    overlay.live_cycle_btn.click()
    assert patches[-1] == {"overlay_live_mode": "off"}

    overlay.lock_btn.click()
    assert patches[-1] == {"overlay_click_through": True}
    overlay.apply_settings(replace(overlay.settings, overlay_click_through=True))
    assert bool(overlay.windowFlags() & Qt.WindowType.WindowTransparentForInput)

    overlay.apply_settings(replace(overlay.settings, overlay_click_through=False))
    assert not bool(overlay.windowFlags() & Qt.WindowType.WindowTransparentForInput)

    overlay.close_btn.click()
    assert hidden == [True]
    overlay.close()


def test_overlay_studio_categories_draft_sync_click_through_and_auto_open(studio, app):
    studio.navigate(2)
    editor = studio.overlay_editor
    assert len(editor.category_buttons) == 3
    assert editor.category_pages.currentIndex() == 0
    assert editor.preview.view.live_original and editor.preview.view.live_translation

    # Switch live preview strip to raw -> sample preview drops draft translation
    editor.live_mode.setCurrentIndex(editor.live_mode.findData("raw"))
    wait_for_timer(editor.render_timer)
    assert editor.preview.view.live_original and not editor.preview.view.live_translation

    # Switch back to full and toggle Translate live previews -> syncs with SettingsPage
    editor.live_mode.setCurrentIndex(editor.live_mode.findData("full"))
    editor.checks["draft_translation"].setChecked(False)
    assert not studio.drafts.isChecked()
    assert not editor.draft_warning.isHidden()
    editor.checks["draft_translation"].setChecked(True)
    assert studio.drafts.isChecked()

    # Click-through lock exposes Unlock button in OverlayPage header
    editor.checks["overlay_click_through"].setChecked(True)
    assert not studio.unlock_overlay_button.isHidden()
    studio.unlock_overlay_button.click()
    assert not editor.settings.overlay_click_through
    assert studio.unlock_overlay_button.isHidden()

    # Category switching works cleanly
    editor.category_buttons[1].click()
    assert editor.category_pages.currentIndex() == 1
    editor.category_buttons[2].click()
    assert editor.category_pages.currentIndex() == 2

    # Auto-open starts overlay on session run
    editor.checks["overlay_auto_open"].setChecked(True)
    assert not studio.overlay.isVisible()
    studio.on_running(True)
    assert studio.overlay.isVisible() and studio.overlay_button.isChecked()
    studio.on_running(False)
    assert not studio.overlay.isVisible()
