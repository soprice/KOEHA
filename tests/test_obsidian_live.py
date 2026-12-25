from dataclasses import replace
from types import SimpleNamespace

from PySide6.QtCore import Qt
from PySide6.QtTest import QSignalSpy, QTest

from koeha.audio.capture import Device
from koeha.core.events import Caption
from koeha.core.settings import MUSIC_VOCAL_VAD, Settings
from koeha.live.prompt_picker import ROLE_IS_HEADER, ROLE_PROFILE_ID
from koeha.translation.prompt_profiles import PromptProfile


def _make_profiles(count: int = 18):
    profiles = []
    for idx in range(count):
        prof = PromptProfile(
            id=f"prof-{idx}",
            name=f"Style {idx:02d}",
            system_prompt="Translate {source_language} to {target_language}.",
            context=f"Context scene alpha-{idx}" if idx % 3 == 0 else "",
            glossary=f"term{idx} = Gloss{idx}" if idx % 2 == 0 else "",
        )
        # Alternate pinning via dynamic attribute and missing attribute to test pre/post-merge compatibility.
        if idx in (2, 7, 14):
            prof.pinned = True
        elif idx % 4 == 1:
            prof.pinned = False
        profiles.append(prof)
    return profiles


def test_pipeline_ribbon_syncs_and_toggles_configure_drawer(studio, monkeypatch):
    assert studio.ribbon.objectName() == "ribbon"
    assert studio.input_controls.objectName() == "drawer"
    for chip in (studio.input_chip, studio.asr_chip, studio.ai_chip):
        assert chip.objectName() == "chipBtn"

    assert studio.input_chip.text().startswith("IN · ")
    assert studio.asr_chip.text().startswith("ASR · ")
    assert studio.ai_chip.text().startswith("AI · ")
    assert studio.ai_chip.text().endswith("▾")

    monkeypatch.setattr("koeha.live.page.devices", lambda _: [Device(7, "USB Studio Mic")])
    studio.controller.settings = replace(studio.controller.settings, device=7, device_name="USB Studio Mic")
    studio.refresh_devices()
    studio.vad_profile.setCurrentIndex(studio.vad_profile.findData(MUSIC_VOCAL_VAD))
    studio.target.setCurrentIndex(studio.target.findData("th"))
    studio.prompt_style.setCurrentIndex(studio.prompt_style.findData("subtitles"))

    assert "USB Studio Mic" in studio.input_chip.text()
    assert "Music/Vocal" in studio.asr_chip.text()
    assert "→ TH · Concise" in studio.ai_chip.text()
    assert "Concise subtitles" in studio.ai_chip.toolTip()
    assert studio.summary.text().startswith(studio.vad_profile.currentText())

    # Clicking IN or ASR chip folds/unfolds the drawer while keeping prompt_style accessible.
    assert studio.setup_button.isChecked() and not studio.input_controls.isHidden()
    studio.input_chip.click()
    assert not studio.setup_button.isChecked() and studio.input_controls.isHidden()
    assert studio.prompt_style.isVisible() and studio.prompt_style.isEnabled()

    studio.asr_chip.click()
    assert studio.setup_button.isChecked() and not studio.input_controls.isHidden()
    assert studio.prompt_style.isVisible()


def test_quick_prompt_picker_with_many_profiles_pinned_search_and_selection(studio, app, monkeypatch):
    profiles = _make_profiles(18)
    # Include an object that omits `pinned` completely to verify defensive getattr handling.
    legacy_like = SimpleNamespace(
        id="legacy-style",
        name="Legacy Style",
        system_prompt="Translate {target_language}.",
        context="Special broadcast",
        glossary="星 = Star",
    )
    profiles.append(legacy_like)

    studio.prompt_profiles.profiles = profiles
    studio.prompt_profiles.active_id = "prof-0"
    studio.refresh_prompt_profiles()

    selected_styles = []
    monkeypatch.setattr(
        studio.controller,
        "select_translation_style",
        lambda profile: selected_styles.append(profile.id),
    )

    studio.ai_chip.click()
    app.processEvents()
    picker = studio.prompt_picker
    assert picker.isVisible()
    assert picker.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
    assert picker.objectName() == "popover"
    assert picker._card.objectName() == "popover"
    assert not studio.stage_meta.wordWrap()
    assert picker.windowFlags() & Qt.WindowType.Popup
    assert picker.search_input.objectName() == "searchInput"
    assert picker.prompt_list.objectName() == "promptList"
    assert picker.count_label.text() == "19"

    # Pinned items must be grouped before unpinned items.
    ordered_ids = [
        picker.prompt_list.item(i).data(ROLE_PROFILE_ID)
        for i in range(picker.prompt_list.count())
        if not picker.prompt_list.item(i).data(ROLE_IS_HEADER)
    ]
    assert ordered_ids[:3] == ["prof-2", "prof-7", "prof-14"]
    assert len(ordered_ids) == 19

    # Filter by glossary term.
    picker.search_input.setText("Gloss10")
    filtered_ids = [
        picker.prompt_list.item(i).data(ROLE_PROFILE_ID)
        for i in range(picker.prompt_list.count())
        if not picker.prompt_list.item(i).data(ROLE_IS_HEADER)
    ]
    assert filtered_ids == ["prof-10"]

    # Filter by context on object without `pinned` attribute.
    picker.search_input.setText("Special broadcast")
    filtered_ids = [
        picker.prompt_list.item(i).data(ROLE_PROFILE_ID)
        for i in range(picker.prompt_list.count())
        if not picker.prompt_list.item(i).data(ROLE_IS_HEADER)
    ]
    assert filtered_ids == ["legacy-style"]

    # Non-matching query displays empty message without selectable rows.
    picker.search_input.setText("no-such-profile-xyz")
    selectable = [
        picker.prompt_list.item(i)
        for i in range(picker.prompt_list.count())
        if not picker.prompt_list.item(i).data(ROLE_IS_HEADER)
    ]
    assert selectable == []

    # Filter back to prof-14 and activate with Enter key.
    picker.search_input.setText("Style 14")
    QTest.keyClick(picker.search_input, Qt.Key.Key_Return)
    app.processEvents()
    assert not picker.isVisible()
    assert studio.prompt_style.currentData() == "prof-14"
    assert selected_styles == ["prof-14"]
    assert "Style 14" in studio.ai_chip.text()

    # Clicking "Manage all prompts →" opens Settings -> Translation prompts.
    studio.ai_chip.click()
    app.processEvents()
    picker.manage_button.click()
    app.processEvents()
    assert not picker.isVisible()
    assert studio.pages.currentIndex() == 4
    assert studio.settings_sections.titles[studio.settings_sections.pages.currentIndex()] == "Translation prompts"


def test_focus_stage_layout_renders_prominent_latest_and_dimmed_history(studio):
    assert "stage" in studio.layout_buttons
    assert studio.layout_buttons["stage"].text() == "Focus Stage"
    assert studio.stage_panel.isHidden()

    studio.target.setCurrentIndex(studio.target.findData("th"))
    studio.layout_buttons["stage"].click()
    assert studio.layout_buttons["stage"].isChecked()
    assert not studio.stage_panel.isHidden()
    assert studio.transcripts.isHidden()
    assert Settings.load(studio.controller.root / "settings.json").transcript_layout == "stage"
    assert "Waiting for audio" in studio.stage_view.toPlainText()

    studio.on_caption(Caption(1, 0, 2, "最初の行", True, "บรรทัดแรก"))
    studio.on_caption(Caption(2, 2, 4, "二番目の行", True, "บรรทัดที่สอง"))
    studio.on_caption(Caption(3, 4, 6, "いま話している", False, "กำลังพูดอยู่"))

    plain = studio.stage_view.toPlainText()
    assert "最初の行" in plain
    assert "บรรทัดที่สอง" in plain
    assert "いま話している" in plain
    assert "กำลังพูดอยู่" in plain

    stage_html = studio.stage_view.toHtml()
    assert "font-size:22px" in stage_html
    assert "font-size:13px" in stage_html
    assert "#34d399" in stage_html.lower()

    # Switching back to dual shows the split view with existing captions intact.
    studio.layout_buttons["dual"].click()
    assert studio.stage_panel.isHidden()
    assert not studio.transcripts.isHidden()
    assert "いま話している" in studio.original.toPlainText()
    assert "กำลังพูดอยู่" in studio.translated.toPlainText()


def test_live_updates_only_rebuild_changed_panels_in_the_selected_layout(studio):
    studio.target.setCurrentIndex(studio.target.findData("th"))
    first = Caption(1, 0, 2, "First", True)
    studio.on_caption(first)
    original = QSignalSpy(studio.original.textChanged)
    translated = QSignalSpy(studio.translated.textChanged)
    stage = QSignalSpy(studio.stage_view.textChanged)

    studio.on_caption(replace(first, translation="หนึ่ง"))
    assert original.count() == stage.count() == 0
    assert translated.count() > 0

    studio.set_layout("preview")
    previous = translated.count()
    studio.on_caption(Caption(2, 2, 4, "Second", True, "สอง"))
    assert "Second" in studio.original.toPlainText()
    assert translated.count() == previous and stage.count() == 0

    studio.set_layout("stage")
    assert "สอง" in studio.stage_view.toPlainText()
    previous = original.count(), translated.count()
    studio.on_caption(Caption(3, 4, 6, "Third", True, "สาม"))
    assert "สาม" in studio.stage_view.toPlainText()
    assert (original.count(), translated.count()) == previous
    studio.set_layout("stack")
    assert "Third" in studio.original.toPlainText()
    assert "สาม" in studio.translated.toPlainText()


def test_layout_switch_keeps_latest_line_visible_after_reflow(app, studio):
    studio.resize(920, 650)
    studio.set_layout("stack")
    app.processEvents()
    for i in range(10):
        studio.on_caption(Caption(i, i, i + 1, "Long example sentence. " * 6, True, "คำแปล " * 15))
    app.processEvents()
    studio.set_layout("dual")
    app.processEvents()
    for view in (studio.original, studio.translated):
        bar = view.verticalScrollBar()
        assert bar.value() == bar.maximum() > 0


def test_transcript_html_uses_obsidian_palette_and_draft_highlight(studio):
    studio.target.setCurrentIndex(studio.target.findData("th"))
    studio.on_caption(Caption(1, 0, 2, "確定した文", True, "ประโยคที่จบแล้ว"))
    studio.on_caption(Caption(2, 3, 5, "進行中の文", False, "ประโยคกำลังแปล"))

    orig_html = studio.original.toHtml().lower()
    trans_html = studio.translated.toHtml().lower()
    assert "#34d399" in orig_html
    assert "#111318" in orig_html
    assert "#38bdf8" in trans_html
    assert "cascadia mono" in orig_html or "consolas" in orig_html


def test_all_pages_fit_without_horizontal_overflow_across_window_sizes(app, studio):
    studio.device.addItem("Speakers (High Definition USB Audio Interface) [Loopback]", 99)
    studio.device.setCurrentIndex(studio.device.count() - 1)
    idx = studio.model.findData("cohere-transcribe-2")
    if idx >= 0:
        studio.model.setCurrentIndex(idx)
    studio.vad_profile.setCurrentIndex(studio.vad_profile.findData(MUSIC_VOCAL_VAD))
    studio.update_summary()

    for width, height in ((920, 650), (1050, 740), (1220, 840)):
        studio.resize(width, height)
        studio.show()
        app.processEvents()
        app.processEvents()
        for page_index, area in enumerate(studio.page_scrolls):
            studio.navigate(page_index)
            app.processEvents()
            area.widget().layout().activate()
            app.processEvents()
            assert area.widget().minimumSizeHint().width() <= area.viewport().width(), (
                f"Page {page_index} min width exceeded viewport at {width}x{height}"
            )
            assert area.widget().width() <= area.viewport().width() + 2, (
                f"Page {page_index} overflowed horizontally at {width}x{height}"
            )
        studio.navigate(0)
        app.processEvents()
        assert studio.start_button.mapTo(studio, studio.start_button.rect().bottomRight()).x() <= studio.width()
    studio.hide()


def test_multilingual_target_and_spoken_language_catalog(studio):
    from koeha.translation.prompt_profiles import translation_instruction

    target_codes = [studio.target.itemData(i) for i in range(studio.target.count())]
    spoken_codes = [studio.language.itemData(i) for i in range(studio.language.count())]
    assert target_codes[0] == "off"
    assert spoken_codes[0] == "auto"
    for code in ("ja", "en", "th", "zh", "zh-TW", "ko", "es", "fr", "de", "id", "vi", "pt", "ru", "ar", "hi"):
        assert code in target_codes
    for code in ("ja", "en", "th", "zh", "ko", "es", "fr", "de", "vi", "ar"):
        assert code in spoken_codes

    instruction = translation_instruction(Settings(language="ja", target="vi"))
    assert "Vietnamese" in instruction
    instruction_tw = translation_instruction(Settings(language="ja", target="zh-TW"))
    assert "Chinese (Traditional)" in instruction_tw
