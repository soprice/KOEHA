import json

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QSplitter, QWidget

from koeha.core.events import Caption
from koeha.core.settings import MUSIC_VOCAL_VAD, SPEECH_VAD
from koeha.models.catalog import ALL_MODELS, Progress, by_id
from koeha.preferences.sections import SettingsSections


def test_models_summary_strip_and_dynamic_row_badges(studio):
    assert studio.models_summary_strip.objectName() == "summaryStrip"
    assert studio.models_local_badge.objectName() == "badgeReady"
    assert studio.models_disk_label.text() == "0 MB"
    assert studio.models_count_label.text() == f"0 / {len(ALL_MODELS)}"

    for model in ALL_MODELS:
        assert studio.model_panels[model.id].objectName() == "modelRow"
        _, state, _ = studio.model_controls[model.id]
        assert state.objectName() == "badgeMuted"

    model = by_id("qwen3-asr")
    root = studio.controller.root
    folder = root / "models" / model.id
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "weights.gguf").write_bytes(b"x" * 1_500_000)
    (folder / "ready.json").write_text(json.dumps({"revision": model.revision, "files": ["weights.gguf"]}))
    (root / "runtimes/llama").mkdir(parents=True, exist_ok=True)
    (root / "runtimes/llama/llama-server.exe").touch()
    (root / "vad").mkdir(parents=True, exist_ok=True)
    (root / "vad/silero.onnx").touch()

    studio.refresh_models()
    assert studio.models_disk_label.text() == "2 MB"
    assert studio.models_count_label.text() == f"1 / {len(ALL_MODELS)}"
    _, qwen_state, _ = studio.model_controls["qwen3-asr"]
    assert qwen_state.objectName() == "badgeReady"
    assert not qwen_state.wordWrap()

    studio.on_preparing("whisper-large-v3-turbo", True)
    _, whisper_state, _ = studio.model_controls["whisper-large-v3-turbo"]
    assert whisper_state.objectName() == "badgeAccent"
    studio.on_progress("whisper-large-v3-turbo", Progress("Model files", "weights", "50%", 0.5, 1, 4))
    assert whisper_state.objectName() == "badgeAccent"
    studio.on_progress("whisper-large-v3-turbo", "Setup cancelled")
    studio.on_preparing("whisper-large-v3-turbo", False)
    assert whisper_state.objectName() == "badgeWarn"

    tf_dir = root / "runtimes/transformers"
    tf_dir.mkdir(parents=True, exist_ok=True)
    (tf_dir / "health.json").write_text(json.dumps({"healthy": False}))
    studio.refresh_models()
    _, v3_state, _ = studio.model_controls["whisper-large-v3"]
    assert v3_state.objectName() == "badgeWarn"


def test_sessions_master_detail_search_and_bilingual_html(studio):
    assert isinstance(studio.sessions_splitter, QSplitter)
    assert studio.sessions_splitter.orientation() == Qt.Orientation.Horizontal
    assert studio.sessions_splitter.count() == 2
    assert isinstance(studio.sessions_splitter.widget(0), QFrame)
    assert studio.sessions_splitter.widget(0).objectName() == "card"
    assert studio.sessions_splitter.widget(1).objectName() == "card"
    assert studio.session_search.objectName() == "searchInput"
    assert studio.session_list.objectName() == "sessionList"

    history = studio.controller.history
    s1 = history.create("Karaoke Stream")
    history.save(s1, Caption(1, 8.0, 12.0, "夜空を駆ける", True, "ดั่งดาวตก"))
    s2 = history.create("Game Dev Talk")
    history.save(s2, Caption(1, 65.0, 70.0, "はじめまして", True, "ยินดีที่ได้รู้จัก"))

    studio.refresh_sessions()
    assert studio.session_list.count() == 2
    assert studio.session_count_badge.text() == "2"
    first_item = studio.session_list.item(0)
    assert first_item.sizeHint().height() >= 58
    row_widget = studio.session_list.itemWidget(first_item)
    assert row_widget is not None
    row_labels = [lbl.text() for lbl in row_widget.findChildren(type(studio.session_count_badge))]
    assert len(row_labels) == 2 and any("2026-" in text or ":" in text for text in row_labels)

    studio.session_search.setText("karaoke")
    assert studio.session_list.count() == 1
    assert studio.session_count_badge.text() == "1"
    assert "Karaoke Stream" in studio.session_title_label.full_text
    html_text = studio.session_text.toHtml()
    plain_text = studio.session_text.toPlainText()
    assert "00:08" in plain_text
    assert "夜空を駆ける" in plain_text
    assert "ดั่งดาวตก" in plain_text
    assert "Cascadia Mono" in html_text

    studio.session_search.setText("nonexistent-query")
    assert studio.session_list.count() == 0
    assert studio.session_count_badge.text() == "0"
    assert studio.session_text.toPlainText() == ""
    assert not studio.session_export_button.isEnabled()
    assert not studio.session_delete_button.isEnabled()

    studio.session_search.clear()
    assert studio.session_list.count() == 2


def test_overlay_studio_header_and_status_badge(studio):
    studio.navigate(2)
    assert studio.overlay_action_bar.objectName() == "summaryStrip"
    assert studio.unlock_overlay_button.objectName() == "chipBtn"
    assert studio.overlay_toggle_button.objectName() == "primary"
    assert studio.overlay_status_badge.objectName() == "badgeMuted"

    studio.toggle_overlay()
    assert studio.overlay.isVisible()
    assert studio.overlay_status_badge.objectName() == "badgeReady"

    studio.hide_overlay()
    assert not studio.overlay.isVisible()
    assert studio.overlay_status_badge.objectName() == "badgeMuted"


def test_settings_rail_responsive_collapse_and_badges(studio, app):
    studio.navigate(4)
    sections = studio.settings_sections
    assert sections.menu_rail.width() == 188
    assert sections.menu.objectName() == "settingsMenu"

    standalone = SettingsSections()
    standalone.add_section("General", QWidget())
    standalone.resize(800, 600)
    standalone.show()
    app.processEvents()
    assert standalone.selector.isVisible()
    assert not standalone.menu_rail.isVisible()

    standalone.resize(960, 600)
    app.processEvents()
    assert not standalone.selector.isVisible()
    assert standalone.menu_rail.isVisible()
    standalone.close()

    assert studio.language_badge.objectName() == "badgeMuted"
    assert studio.translation_api_badge.objectName() == "badgeAccent"

    studio.vad_profile.setCurrentIndex(studio.vad_profile.findData(MUSIC_VOCAL_VAD))
    assert studio.vad_badge.objectName() == "badgeAccent"
    studio.vad_profile.setCurrentIndex(studio.vad_profile.findData(SPEECH_VAD))
    assert studio.vad_badge.objectName() == "badgeReady"

    studio.save_history.setChecked(False)
    assert studio.sessions_save_badge.objectName() == "badgeMuted"
    studio.save_history.setChecked(True)
    assert studio.sessions_save_badge.objectName() == "badgeReady"
