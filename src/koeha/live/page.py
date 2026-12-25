"""The Live page: pipeline ribbon, configure drawer, level meter and transcript view."""
import html
import os
import threading
import time
from dataclasses import replace

from PySide6.QtCore import QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QBoxLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from koeha.audio.applications import application_audio_supported, applications
from koeha.audio.capture import devices
from koeha.audio.media_sessions import edge_media_title
from koeha.audio.segmentation import StableText
from koeha.core.i18n import tr
from koeha.core.languages import SPOKEN_LANGUAGE_CHOICES, TARGET_LANGUAGE_CHOICES
from koeha.core.settings import MUSIC_VOCAL_VAD, SPEECH_VAD
from koeha.live.prompt_picker import QuickPromptPicker
from koeha.models.catalog import MODELS, by_id, is_ready
from koeha.recognition.recognizer import CPU_NOTICE
from koeha.translation.connection_profiles import HTTP_WARNING, uses_remote_http
from koeha.ui.components import (
    ElidedChipButton,
    ElidedLabel,
    button,
    card,
    choices,
    format_clock,
    label,
)
from koeha.ui.icons import icon
from koeha.ui.motion import Pulse, fade_in

BUSY_PHASES = {"LOADING", "STOPPING", "WORKING"}


TIMED_PHASES = BUSY_PHASES | {"LIVE"}


PHASE_COLORS = {
    "READY": "#768396",
    "LIVE": "#fb7185",
    "LOADING": "#fbbf24",
    "STOPPING": "#fbbf24",
    "WORKING": "#fbbf24",
}
VAD_PROFILE_HELP = (
    "Start with Speech for dialogue. Music/Vocal can recover masked voices and may caption instruments."
)


def _clip(text: str, limit: int = 18) -> str:
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    return text[: max(1, limit - 1)].rstrip() + "…"


def _obsidian_empty_html(title: str, hint: str = "") -> str:
    return (
        "<div style='margin-top:52px;' align='center'>"
        f"<div style='font-size:16px;font-weight:600;color:#ECEEF2;'>{html.escape(tr(title))}</div>"
        + (
            f"<div style='font-size:13px;color:#768396;margin-top:6px;'>{html.escape(tr(hint))}</div>"
            if hint
            else ""
        )
        + "</div>"
    )


def phase_for(status):
    """Map the controller's status line to the short state shown beside the live controls."""
    if status == "Ready":
        return "READY"
    if status == "Listening":
        return "LIVE"
    if status.startswith(("Loading", "Warming")):
        return "LOADING"
    if status.startswith(("Stopping", "Finishing", "Cancelling")):
        return "STOPPING"
    return "WORKING"


def merge_caption(previous, caption):
    """Combine recognizer and translator updates for one utterance without regressing either.

    Previews arrive without a translation and draft translations arrive for an older preview,
    so each update keeps the newest text and the latest known translation while tracking whether
    the translation is still a draft and which source text produced it.
    """
    if previous is None:
        if caption.translation and not caption.final:
            return replace(
                caption,
                translation_draft=True,
                translated_source=caption.translated_source or caption.text,
            )
        if caption.translation and not caption.translated_source:
            return replace(caption, translated_source=caption.text)
        return caption
    if previous.final and not caption.final:
        return None
    if not caption.final and previous.end > caption.end:
        if not previous.text:
            return None  # A late draft must not restore a preview that ASR cleared.
        if caption.translation or caption.translation_error:
            return replace(
                previous,
                translation=caption.translation or previous.translation,
                translation_error=caption.translation_error or previous.translation_error,
                translation_draft=not previous.final if caption.translation else previous.translation_draft,
                translated_source=(
                    (caption.translated_source or caption.text)
                    if caption.translation
                    else previous.translated_source
                ),
            )
        return None  # Ignore obsolete recognition results, including for prefix stability.
    if not caption.translation and not caption.translation_error:
        if not caption.text:
            return replace(
                caption,
                translation="",
                translation_error="",
                translation_draft=False,
                translated_source="",
            )
        return replace(
            caption,
            translation=previous.translation,
            translation_draft=bool(previous.translation) and (previous.translation_draft or not previous.final),
            translated_source=previous.translated_source or (previous.text if previous.translation else ""),
        )
    return replace(
        caption,
        translation_draft=caption.translation_draft or not caption.final,
        translated_source=caption.translated_source or caption.text,
    )


class _TranscriptView(QTextBrowser):
    """Keep selection and scroll position when another panel receives an update."""

    _last_html = None

    def show_html(self, content):
        if content == self._last_html:
            return
        self._last_html = content
        self.setHtml(content)
        self.scroll_to_latest()

    def scroll_to_latest(self):
        scrollbar = self.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())


class LivePage:
    """MainWindow mixin. The Live page: pipeline ribbon, configure drawer, level meter and transcript view.

    Relies on the shell for self.controller, self.page, self.navigate, self.show_error and
    self.update_activity; see koeha.ui.main_window."""

    edge_media_loaded = Signal(int, str)

    def build_live(self):
        page, layout = self.page("Live Transcription", "Original speech and translation, without leaving the workspace.")
        settings = self.controller.settings

        # Responsive Pipeline Ribbon: Row 1 holds primary session controls; Row 2 holds eliding pipeline chips.
        self.ribbon = QFrame()
        self.ribbon.setObjectName("ribbon")
        self.ribbon.setMinimumWidth(0)
        ribbon_outer = QVBoxLayout(self.ribbon)
        ribbon_outer.setContentsMargins(12, 8, 12, 8)
        ribbon_outer.setSpacing(7)

        ribbon_top = QHBoxLayout()
        ribbon_top.setContentsMargins(0, 0, 0, 0)
        ribbon_top.setSpacing(8)

        pill = QFrame()
        pill.setObjectName("pill")
        pill.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        pill_layout = QHBoxLayout(pill)
        pill_layout.setContentsMargins(10, 5, 12, 5)
        pill_layout.setSpacing(7)
        self.state_dot = QLabel("●")
        self.state_dot.setStyleSheet(f"color:{PHASE_COLORS['READY']}; font-size:11px;")
        self.state_pulse = Pulse(self.state_dot)
        self.state_label = QLabel("READY")
        self.state_label.setObjectName("state")
        self.state_time = QLabel("")
        self.state_time.setObjectName("timer")
        for widget in (self.state_dot, self.state_label, self.state_time):
            pill_layout.addWidget(widget)
        ribbon_top.addWidget(pill)

        self.level_widget = QWidget()
        level = QHBoxLayout(self.level_widget)
        level.setContentsMargins(2, 0, 2, 0)
        level.setSpacing(6)
        level_icon = QLabel()
        level_icon.setPixmap(icon("audio", "#768396").pixmap(14, 14))
        self.meter = QProgressBar()
        self.meter.setObjectName("meter")
        self.meter.setRange(0, 100)
        self.meter.setValue(0)
        self.meter.setTextVisible(False)
        self.meter.setFixedWidth(78)
        self.meter.setAccessibleName(tr("Input level"))
        self.meter.setToolTip(tr("Input level"))
        level.addWidget(level_icon)
        level.addWidget(self.meter)
        ribbon_top.addWidget(self.level_widget)

        ribbon_top.addStretch(1)

        self.mode = choices([("Live Preview", "sentence"), ("Finalized Chunks", "chunk")], settings.mode)
        self.mode.setAccessibleName(tr("Delivery mode"))
        self.mode.setMinimumWidth(120)
        self.mode.setMaximumWidth(165)
        ribbon_top.addWidget(self.mode)

        self.setup_button = QPushButton(tr("Configure"))
        self.setup_button.setObjectName("ghost")
        self.setup_button.setCheckable(True)
        self.setup_button.setChecked(True)
        self.setup_button.setIcon(icon("chevron_down", "#a9b4c4"))
        self.setup_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setup_button.setToolTip(tr("Show or hide input, recognition and translation setup"))
        self.setup_button.toggled.connect(self.show_setup)
        self.setup_button.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        ribbon_top.addWidget(self.setup_button)

        self.start_button = button("Start Live", self.toggle_live, "primary")
        self.start_button.setIcon(icon("live", "#071f18"))
        self.start_button.setToolTip(tr("Start or stop live transcription") + "  (Ctrl+Enter)")
        self.start_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.start_button.setMinimumWidth(114)
        ribbon_top.addWidget(self.start_button)
        ribbon_outer.addLayout(ribbon_top)

        ribbon_flow = QHBoxLayout()
        ribbon_flow.setContentsMargins(0, 0, 0, 0)
        ribbon_flow.setSpacing(6)

        self.input_chip = ElidedChipButton()
        self.input_chip.setObjectName("chipBtn")
        self.input_chip.setCursor(Qt.CursorShape.PointingHandCursor)
        ribbon_flow.addWidget(self.input_chip)

        arrow_in = QLabel("→")
        arrow_in.setObjectName("muted")
        arrow_in.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        ribbon_flow.addWidget(arrow_in)

        self.asr_chip = ElidedChipButton()
        self.asr_chip.setObjectName("chipBtn")
        self.asr_chip.setCursor(Qt.CursorShape.PointingHandCursor)
        ribbon_flow.addWidget(self.asr_chip)

        arrow_asr = QLabel("→")
        arrow_asr.setObjectName("muted")
        arrow_asr.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        ribbon_flow.addWidget(arrow_asr)

        self.ai_chip = ElidedChipButton()
        self.ai_chip.setObjectName("chipBtn")
        self.ai_chip.setCursor(Qt.CursorShape.PointingHandCursor)
        ribbon_flow.addWidget(self.ai_chip)
        ribbon_flow.addStretch(1)
        ribbon_outer.addLayout(ribbon_flow)

        layout.addWidget(self.ribbon)

        # Progressive-disclosure Configure Drawer (folded away automatically while Live runs).
        self.input_controls = QFrame()
        self.input_controls.setObjectName("drawer")
        self.input_controls.setMinimumWidth(0)
        setup = QVBoxLayout(self.input_controls)
        setup.setContentsMargins(12, 12, 12, 10)
        setup.setSpacing(10)

        self.drawer_columns = QBoxLayout(QBoxLayout.Direction.LeftToRight)
        self.drawer_columns.setSpacing(10)
        options = self.drawer_columns

        self.source = choices(
            [("System audio / loopback", "system"), ("Microphone", "microphone"), ("Application audio", "application")],
            settings.source,
        )
        self.device = choices([])
        self.device.opening.connect(self._refresh_device_choices)
        self.application_picker = choices([])
        self.application_picker.setPlaceholderText(tr("Choose an application"))
        self.application_picker.opening.connect(self.refresh_applications)
        self.application_picker.currentTextChanged.connect(self.update_application_tooltip)
        self.application_status = label("", "muted")
        self.edge_media_pid = None
        self.edge_media_pending = False
        self.edge_media_title = ""
        self.edge_media_loaded.connect(self.update_edge_media)

        self.model = choices([(m.name, m.id) for m in MODELS], settings.model)
        self.vad_profile = choices(
            [("Speech (dialogue)", SPEECH_VAD), ("Music/Vocal (singing)", MUSIC_VOCAL_VAD)],
            settings.vad_profile,
        )
        self.vad_profile.setAccessibleDescription(tr(VAD_PROFILE_HELP))
        self.language = choices(SPOKEN_LANGUAGE_CHOICES, settings.language)
        self.language.setMaxVisibleItems(12)

        self.provider = choices(
            [(p.name, p.id) for p in settings.translation_profiles] or [("Default", "default")],
            settings.translation_profile,
        )
        self.provider.currentIndexChanged.connect(self.select_connection_profile)
        self.target = choices(TARGET_LANGUAGE_CHOICES, settings.target)
        self.target.setMaxVisibleItems(12)
        self.live_translation_model = choices([])
        self.live_translation_model.setPlaceholderText(tr("Select a model"))
        self.live_translation_model.currentIndexChanged.connect(self.select_translation_model)
        self.live_translation_load = button("Load models", lambda: self.connections.load_models(), "ghost")
        self.live_translation_status = ElidedLabel()
        self.live_translation_status.setObjectName("muted")
        self.live_translation_status.setTextFormat(Qt.TextFormat.PlainText)

        self.prompt_style = choices([(p.name, p.id) for p in settings.prompt_profiles], settings.prompt_profile)
        self.prompt_style.setAccessibleName(tr("Translation style"))
        self.prompt_style.currentIndexChanged.connect(self.select_prompt_profile)
        self.quick_prompt_button = button(
            "Quick pick",
            lambda: self.open_prompt_picker(self.quick_prompt_button),
            "chipBtn",
        )
        self.quick_prompt_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.quick_prompt_button.setToolTip(tr("Search and pick a translation prompt style"))
        self.edit_prompts_button = button("Manage", self.show_prompt_settings, "ghost")
        self.edit_prompts_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.edit_prompts_button.setToolTip(tr("Open Translation Prompts library in Settings"))

        for title, glyph, fields in [
            ("AUDIO INPUT", "audio", [("Capture source", self.source), ("Audio device", self.device)]),
            (
                "RECOGNITION",
                "wave",
                [
                    ("ASR model", self.model),
                    ("Spoken language", self.language),
                    ("Voice detection profile", self.vad_profile),
                ],
            ),
            (
                "TRANSLATION",
                "languages",
                [
                    ("Connection profile", self.provider),
                    ("Target language", self.target),
                    ("Translation model", self.live_translation_model),
                ],
            ),
        ]:
            panel, panel_layout = card("inputCard")
            panel.setMinimumWidth(0)
            panel_layout.setSpacing(6)
            header = QHBoxLayout()
            header.setSpacing(6)
            mark = QLabel()
            mark.setPixmap(icon(glyph, "#768396").pixmap(14, 14))
            header.addWidget(mark)
            header.addWidget(label(title, "section"), 1)
            panel_layout.addLayout(header)
            for name, widget in fields:
                field_label = label(name, "muted")
                field_label.setBuddy(widget)
                panel_layout.addWidget(field_label)
                widget.setAccessibleName(tr(name))
                widget.setMinimumWidth(0)
                widget.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
                panel_layout.addWidget(widget)
                if widget is self.device:
                    self.device_label = field_label
            if title == "AUDIO INPUT":
                self.audio_input_panel = panel
                self.application_fields = QWidget()
                app_layout = QVBoxLayout(self.application_fields)
                app_layout.setContentsMargins(0, 0, 0, 0)
                app_layout.setSpacing(6)
                app_label = label("Application", "muted")
                app_label.setBuddy(self.application_picker)
                self.application_picker.setAccessibleName(tr("Application"))
                app_layout.addWidget(app_label)
                app_layout.addWidget(self.application_picker)
                row = QHBoxLayout()
                row.addWidget(self.application_status, 1)
                refresh = button("Refresh apps", self.refresh_applications, "ghost")
                self.refresh_apps_button = refresh
                row.addWidget(refresh, alignment=Qt.AlignmentFlag.AlignTop)
                app_layout.addLayout(row)
                panel_layout.addWidget(self.application_fields)
                self.application_fields.hide()
            if title == "RECOGNITION":
                self.recognition_panel = panel
                panel_layout.addWidget(label(VAD_PROFILE_HELP, "muted"))
            if title == "TRANSLATION":
                self.translation_panel = panel
                status_row = QHBoxLayout()
                status_row.addWidget(self.live_translation_status, 1)
                status_row.addWidget(self.live_translation_load, alignment=Qt.AlignmentFlag.AlignTop)
                panel_layout.addLayout(status_row)

                style_header = QHBoxLayout()
                style_header.setContentsMargins(0, 0, 0, 0)
                style_header.setSpacing(6)
                style_label = label("Translation style", "muted")
                style_label.setBuddy(self.prompt_style)
                style_label.setWordWrap(False)
                style_header.addWidget(style_label, 1)
                style_header.addWidget(self.quick_prompt_button)
                style_header.addWidget(self.edit_prompts_button)
                panel_layout.addLayout(style_header)
                self.drawer_prompt_slot = QHBoxLayout()
                self.drawer_prompt_slot.setContentsMargins(0, 0, 0, 0)
                self.drawer_prompt_slot.setSpacing(6)
                self.prompt_style.setMinimumWidth(0)
                self.prompt_style.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
                self.drawer_prompt_slot.addWidget(self.prompt_style, 1)
                panel_layout.addLayout(self.drawer_prompt_slot)
            panel_layout.addStretch()
            options.addWidget(panel, 1)

        setup.addLayout(options)

        drawer_footer = QHBoxLayout()
        drawer_footer.setContentsMargins(0, 0, 0, 0)
        drawer_footer.addStretch(1)
        self.advanced_button = button("More settings", lambda: self.navigate(4), "link")
        self.advanced_button.setCursor(Qt.CursorShape.PointingHandCursor)
        drawer_footer.addWidget(self.advanced_button)
        setup.addLayout(drawer_footer)

        self.input_chip.clicked.connect(lambda: self._toggle_drawer_from_chip(self.source))
        self.asr_chip.clicked.connect(lambda: self._toggle_drawer_from_chip(self.model))
        self.ai_chip.clicked.connect(lambda: self.open_prompt_picker(self.ai_chip))

        for combo in (
            self.source,
            self.device,
            self.application_picker,
            self.model,
            self.language,
            self.vad_profile,
            self.target,
            self.mode,
            self.prompt_style,
            self.live_translation_model,
        ):
            combo.currentIndexChanged.connect(self.update_summary)
        self.source.currentIndexChanged.connect(self.on_audio_source_changed)
        self.device.currentIndexChanged.connect(self.apply_live_audio_input)
        self.device.activated.connect(self.apply_live_audio_input)
        self.application_picker.currentIndexChanged.connect(self.apply_live_audio_input)
        self.application_picker.activated.connect(self.apply_live_audio_input)
        layout.addWidget(self.input_controls)

        # Compact single-line recap + live prompt selector shown only when the Configure drawer is folded.
        self.folded_bar = QFrame()
        self.folded_bar.setObjectName("pill")
        folded_layout = QHBoxLayout(self.folded_bar)
        folded_layout.setContentsMargins(12, 5, 10, 5)
        folded_layout.setSpacing(10)
        self.summary = ElidedLabel()
        self.summary.setObjectName("muted")
        folded_layout.addWidget(self.summary, 1)
        style_hint = label("Style", "muted")
        style_hint.setWordWrap(False)
        folded_layout.addWidget(style_hint)
        self.subbar_prompt_slot = QHBoxLayout()
        self.subbar_prompt_slot.setContentsMargins(0, 0, 0, 0)
        self.subbar_prompt_slot.setSpacing(6)
        folded_layout.addLayout(self.subbar_prompt_slot)
        self.folded_bar.hide()
        layout.addWidget(self.folded_bar)

        self.translation_http_warning = label(HTTP_WARNING, "warning")
        layout.addWidget(self.translation_http_warning)

        # Transcript view subbar: responsive segmented mode switcher + floating overlay toggle.
        self.views_layout = QBoxLayout(QBoxLayout.Direction.LeftToRight)
        self.views_layout.setContentsMargins(0, 0, 0, 0)
        self.views_layout.setSpacing(8)

        segments_row = QHBoxLayout()
        segments_row.setContentsMargins(0, 0, 0, 0)
        segments_row.setSpacing(0)
        self.view_label = label("TRANSCRIPT VIEW", "section")
        self.view_label.setWordWrap(False)
        segments_row.addWidget(self.view_label)
        segments_row.addSpacing(10)
        self.layout_buttons = {}
        modes = [
            ("dual", "Side by side"),
            ("stack", "Stacked"),
            ("preview", "Original only"),
            ("stage", "Focus Stage"),
        ]
        positions = ["first", "middle", "middle", "last"]
        for index, (mode, title) in enumerate(modes):
            segment = QPushButton(tr(title))
            segment.setObjectName("segment")
            segment.setProperty("position", positions[index])
            segment.setCheckable(True)
            segment.setAutoExclusive(True)
            segment.setCursor(Qt.CursorShape.PointingHandCursor)
            segment.clicked.connect(lambda checked=False, m=mode: self.set_layout(m, remember=True))
            segments_row.addWidget(segment)
            self.layout_buttons[mode] = segment
        segments_row.addStretch(1)
        self.views_layout.addLayout(segments_row, 1)

        self.overlay_button = QPushButton(tr("Floating captions"))
        self.overlay_button.setObjectName("ghost")
        self.overlay_button.setIcon(icon("overlay", "#a9b4c4"))
        self.overlay_button.setCheckable(True)
        self.overlay_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.overlay_button.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self.overlay_button.clicked.connect(self.toggle_overlay)
        self.views_layout.addWidget(self.overlay_button)

        layout.addSpacing(2)
        layout.addLayout(self.views_layout)

        self.transcripts = QSplitter(Qt.Orientation.Horizontal)
        self.transcripts.setHandleWidth(10)
        self.original_panel, self.original = self.transcript_panel("Original transcript")
        self.translated_panel, self.translated = self.transcript_panel("Translation")
        self.transcripts.addWidget(self.original_panel)
        self.transcripts.addWidget(self.translated_panel)
        self.transcripts.setChildrenCollapsible(False)
        self.transcripts.setStretchFactor(0, 1)
        self.transcripts.setStretchFactor(1, 1)
        self.transcripts.setMinimumHeight(270)
        layout.addWidget(self.transcripts, 1)

        self.stage_panel, stage_layout = card()
        stage_layout.setContentsMargins(18, 14, 18, 14)
        stage_layout.setSpacing(8)
        stage_header = QHBoxLayout()
        stage_header.setSpacing(8)
        stage_header.addWidget(label("Focus Stage", "panelTitle"))
        stage_header.addStretch(1)
        self.stage_meta = label("", "mono")
        self.stage_meta.setWordWrap(False)
        stage_header.addWidget(self.stage_meta)
        stage_layout.addLayout(stage_header)
        self.stage_view = _TranscriptView()
        self.stage_view.setOpenExternalLinks(False)
        self.stage_view.setMinimumHeight(180)
        self.stage_view.setAccessibleName(tr("Focus Stage"))
        stage_layout.addWidget(self.stage_view, 1)
        self.stage_panel.setMinimumHeight(270)
        self.stage_panel.hide()
        layout.addWidget(self.stage_panel, 1)

        self.prompt_picker = QuickPromptPicker(page)
        self.prompt_picker.profileChosen.connect(self._apply_picked_prompt)
        self.prompt_picker.manageRequested.connect(self.show_prompt_settings)

        self.update_summary()
        return page

    def transcript_panel(self, title):
        panel, layout = card()
        panel.setMinimumWidth(0)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.addWidget(label(title, "panelTitle"))
        text = _TranscriptView()
        text.setOpenExternalLinks(False)
        text.setMinimumHeight(85)
        text.setAccessibleName(tr(title))
        layout.addWidget(text, 1)
        return panel, text

    def update_live_responsive(self):
        """Adapt the Live workspace smoothly to narrow windows, wide locales, and Windows DPI scaling."""
        width = self.workspace_width() if hasattr(self, "workspace_width") else self.width()
        inner = max(0, width - 56)
        if hasattr(self, "drawer_columns"):
            stacked = width < 820
            self.drawer_columns.setDirection(
                QBoxLayout.Direction.TopToBottom if stacked else QBoxLayout.Direction.LeftToRight
            )
        if hasattr(self, "views_layout") and hasattr(self, "layout_buttons"):
            seg_w = sum(btn.sizeHint().width() for btn in self.layout_buttons.values())
            ov_w = self.overlay_button.sizeHint().width() if hasattr(self, "overlay_button") else 0
            lbl_w = (self.view_label.sizeHint().width() + 10) if hasattr(self, "view_label") else 0
            if hasattr(self, "view_label"):
                self.view_label.setVisible(seg_w + ov_w + lbl_w + 16 <= inner)
            self.views_layout.setDirection(
                QBoxLayout.Direction.TopToBottom if (seg_w + ov_w + 16 > inner) else QBoxLayout.Direction.LeftToRight
            )

    def _toggle_drawer_from_chip(self, focus_widget=None):
        opening = not self.setup_button.isChecked()
        self.setup_button.setChecked(opening)
        if opening and focus_widget is not None:
            focus_widget.setFocus()

    def open_prompt_picker(self, anchor=None):
        """Show the searchable Quick Prompt Picker anchored near the clicked chip or button."""
        profiles = (
            self.prompt_profiles.profiles
            if hasattr(self, "prompt_profiles")
            else self.controller.settings.prompt_profiles
        )
        active_id = self.prompt_style.currentData() or self.controller.settings.prompt_profile
        self.prompt_picker.set_profiles(profiles, active_id=active_id)
        self.prompt_picker.show_near(anchor or self.ai_chip)

    def _apply_picked_prompt(self, profile_id: str):
        index = self.prompt_style.findData(profile_id)
        if index >= 0:
            if index != self.prompt_style.currentIndex():
                self.prompt_style.setCurrentIndex(index)
            else:
                self.select_prompt_profile()
        self.update_summary()

    def _place_prompt_style(self, in_drawer: bool):
        if not hasattr(self, "drawer_prompt_slot") or not hasattr(self, "subbar_prompt_slot"):
            return
        if in_drawer:
            if self.drawer_prompt_slot.indexOf(self.prompt_style) == -1:
                self.subbar_prompt_slot.removeWidget(self.prompt_style)
                self.drawer_prompt_slot.insertWidget(0, self.prompt_style, 1)
            self.prompt_style.setMinimumWidth(0)
            self.prompt_style.setMaximumWidth(16777215)
        else:
            if self.subbar_prompt_slot.indexOf(self.prompt_style) == -1:
                self.drawer_prompt_slot.removeWidget(self.prompt_style)
                self.subbar_prompt_slot.addWidget(self.prompt_style)
            self.prompt_style.setMinimumWidth(110)
            self.prompt_style.setMaximumWidth(185)
        self.prompt_style.setVisible(True)

    def _sync_pipeline_chips(self):
        if not hasattr(self, "input_chip"):
            return
        source_kind = self.source.currentData()
        application = self.application_picker.currentData()
        if source_kind == "application":
            in_name = application.name if application else tr("Choose app")
            in_full = f"{self.source.currentText()}: {in_name}"
        elif self.device.currentData() is not None:
            in_name = self.device.currentText()
            in_full = f"{self.source.currentText()}: {in_name}"
        else:
            in_name = "Mic" if source_kind == "microphone" else "System"
            in_full = self.source.currentText()
        self.input_chip.setText(f"IN · {_clip(in_name, 16)}")
        self.input_chip.setToolTip(in_full)

        model_full = self.model.currentText()
        model_short = model_full.split(" · ")[0]
        vad_short = "Music/Vocal" if self.vad_profile.currentData() == MUSIC_VOCAL_VAD else "Speech"
        self.asr_chip.setText(f"ASR · {_clip(model_short, 18)} · {vad_short}")
        self.asr_chip.setToolTip(f"{model_full} · {self.language.currentText()} · {self.vad_profile.currentText()}")

        target_code = self.target.currentData()
        target_short = "Off" if target_code == "off" else str(target_code).upper()
        provider_name = self.provider.currentText() or "Default"
        prompt_name = self.prompt_style.currentText() or tr("Default")
        self.ai_chip.setText(
            f"AI · {_clip(provider_name, 12)} → {target_short} · {_clip(prompt_name, 14)} ▾"
        )
        self.ai_chip.setToolTip(
            f"{provider_name} → {self.target.currentText()} · {prompt_name}"
        )
        if hasattr(self, "stage_meta"):
            self.stage_meta.setText(f"{model_short} · {target_short} · {prompt_name}")

    def _populate_devices(self, preferred_index, preferred_name):
        with QSignalBlocker(self.device):
            self.device.clear()
            self.device.addItem(tr("System default"), None)
            try:
                for device in devices(self.source.currentData()):
                    self.device.addItem(device.name, device.index)
                # Device indexes shift when hardware changes; the saved name identifies the device.
                if preferred_index is None:
                    selected = -1
                elif preferred_name:
                    selected = self.device.findText(preferred_name, Qt.MatchFlag.MatchExactly)
                else:
                    selected = self.device.findData(preferred_index)
                if selected > 0:
                    self.device.setCurrentIndex(selected)
            except Exception as error:
                self.show_error("Audio devices: " + str(error))
        self.device.setToolTip(self.device.currentText())
        self.update_summary()

    def refresh_devices(self):
        by_app = self.source.currentData() == "application"
        self.device_label.setVisible(not by_app)
        self.device.setVisible(not by_app)
        self.application_fields.setVisible(by_app)
        if by_app:
            self.refresh_applications()
            return
        settings = self.controller.settings
        self._populate_devices(settings.device, settings.device_name)

    def _refresh_device_choices(self):
        if self.source.currentData() == "application":
            return
        current_index = self.device.currentData()
        current_name = self.device.currentText() if current_index is not None else ""
        self._populate_devices(current_index, current_name)

    def on_audio_source_changed(self):
        self.refresh_devices()
        self.apply_live_audio_input()

    def apply_live_audio_input(self):
        if not self.active or self.phase == "STOPPING":
            return
        source = self.source.currentData()
        if source == "application":
            application = self.application_picker.currentData()
            if application is None:
                if application_audio_supported() and self.application_picker.count() > 0:
                    self.application_status.setText(tr("Choose an application to switch audio input."))
                    self.application_status.setVisible(True)
                return
            if self.controller.switch_audio_input("application", application=application):
                if self.application_status.text() == tr("Choose an application to switch audio input."):
                    self.application_status.clear()
                    self.application_status.setVisible(False)
                if self.banner.isVisible() and self.banner.text() != tr(CPU_NOTICE):
                    self.banner.hide()
                self.remember(source="application", application_path=application.executable)
            return
        device = self.device.currentData()
        device_name = self.device.currentText() if device is not None else ""
        if self.controller.switch_audio_input(source, device, device_name):
            if self.banner.isVisible() and self.banner.text() != tr(CPU_NOTICE):
                self.banner.hide()
            self.remember(source=source, device=device, device_name=device_name)

    def refresh_applications(self):
        chosen = self.application_picker.currentData()
        saved_path = chosen.executable if chosen else self.controller.settings.application_path
        supported = application_audio_supported()
        available = []
        message = ""
        try:
            if supported:
                available = applications()
        except OSError as error:
            message = str(error)
        edge_pids = [app.pid for app in available if app.is_edge]
        edge_pid = edge_pids[0] if len(edge_pids) == 1 else None
        if edge_pid != self.edge_media_pid:
            self.edge_media_pid = edge_pid
            self.edge_media_title = ""
        with QSignalBlocker(self.application_picker):
            self.application_picker.clear()
            matching = []
            selected = -1
            for index, app in enumerate(available):
                title = self.edge_media_title if app.pid == edge_pid and self.edge_media_title else app.title
                text = f"{app.name} · {title}"
                self.application_picker.addItem(text, app)
                self.application_picker.setItemData(index, text, Qt.ItemDataRole.ToolTipRole)
                if os.path.normcase(app.executable) == os.path.normcase(saved_path):
                    matching.append(index)
                    if chosen and chosen.pid == app.pid:
                        selected = index
            if selected < 0 and len(matching) == 1 and not chosen:
                selected = matching[0]
            self.application_picker.setCurrentIndex(selected)
        self.update_application_tooltip()
        self.application_picker.setEnabled(bool(available))
        self.refresh_apps_button.setEnabled(supported)
        if not supported:
            message = tr("Application audio requires Windows build 20348 or later.")
        elif not message and not available:
            message = tr("Open an app, then refresh the list.")
        elif not message and self.active and selected < 0:
            message = tr("Choose an application to switch audio input.")
        self.application_status.setText(message)
        self.application_status.setVisible(bool(message))
        self.update_summary()
        self.request_edge_media()

    def request_edge_media(self):
        pid = self.edge_media_pid
        if pid is None or self.edge_media_pending:
            return
        self.edge_media_pending = True

        def work():
            title = edge_media_title()
            try:
                self.edge_media_loaded.emit(pid, title)
            except RuntimeError:
                pass  # The Live window was destroyed while Windows was returning the title.

        threading.Thread(target=work, name="koeha-edge-media", daemon=True).start()

    def update_edge_media(self, pid, title):
        self.edge_media_pending = False
        if pid != self.edge_media_pid:
            self.request_edge_media()
            return
        self.edge_media_title = title
        for index in range(self.application_picker.count()):
            app = self.application_picker.itemData(index)
            if app.pid == pid:
                text = f"{app.name} · {title or app.title}"
                self.application_picker.setItemText(index, text)
                self.application_picker.setItemData(index, text, Qt.ItemDataRole.ToolTipRole)
                break

    def update_application_tooltip(self):
        text = self.application_picker.currentText()
        app = self.application_picker.currentData()
        if app and app.is_edge:
            text += "\n" + tr("Captures audio from all Edge tabs in this browser process.")
        self.application_picker.setToolTip(text)

    def toggle_live(self):
        if self.active:
            self.controller.stop()
            self.start_button.setEnabled(False)
            return
        by_app = self.source.currentData() == "application"
        application = self.application_picker.currentData()
        if by_app and application is None:
            self.show_error(
                "Choose an application in Live before starting."
                if application_audio_supported()
                else "Application audio requires Windows build 20348 or later."
            )
            return
        if self.save_settings():
            settings = self.controller.settings
            builtin_model = self.controller._builtin_translation_model(settings)
            if (
                builtin_model is not None
                and is_ready(self.controller.root, by_id(settings.model))
                and not is_ready(self.controller.root, builtin_model)
            ):
                if self._prompt_builtin_translation_download(builtin_model):
                    self.show_model_download(builtin_model.id)
                else:
                    self.show_error(
                        "Download the selected built-in translation model in Models before starting.",
                        action_text="Go to Models",
                        action=lambda mid=builtin_model.id: self.show_model_download(mid),
                    )
                return
            if by_app:
                self.controller.start(application=application)
            else:
                self.controller.start()

    def _prompt_builtin_translation_download(self, model) -> bool:
        """Inform the user that built-in translation needs an extra download and offer a warp to Models."""
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Information)
        box.setWindowTitle(tr("Additional model download required"))
        box.setText(
            tr(
                "Built-in local translation requires downloading {model} ({size}) and its GPU runtime first.\n\n"
                "Go to Models to download it now?"
            ).format(model=model.name, size=model.size.split(" · ")[0])
        )
        warp_button = box.addButton(tr("Go to Models"), QMessageBox.ButtonRole.AcceptRole)
        box.addButton(tr("Cancel"), QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(warp_button)
        box.exec()
        return box.clickedButton() is warp_button

    def show_setup(self, visible):
        self.input_controls.setVisible(visible)
        self._place_prompt_style(visible)
        self.setup_button.setIcon(icon("chevron_down" if visible else "chevron_right", "#a9b4c4"))
        self.setup_button.setAccessibleDescription(tr("Expanded") if visible else tr("Collapsed"))
        if visible:
            fade_in(self.input_controls)
        self.update_summary()

    def show_vad_setup(self):
        self.navigate(0)
        self.setup_button.setChecked(True)
        self.vad_profile.setFocus()

    def update_summary(self):
        """One-line recap of the setup, synced with the pipeline chips."""
        if not hasattr(self, "summary"):
            return
        target = self.target.currentData()
        endpoint = (
            self.connections.endpoint.text()
            if hasattr(self, "connections")
            else self.controller.settings.translation_url
        )
        self.translation_http_warning.setVisible(target != "off" and uses_remote_http(endpoint))
        application = self.application_picker.currentData()
        source = (
            application.name
            if self.source.currentData() == "application" and application
            else self.source.currentText()
        )
        parts = [
            self.vad_profile.currentText(),
            source,
            self.model.currentText().split(" · ")[0],
            self.language.currentText() + (" → " + self.target.currentText() if target != "off" else ""),
            self.mode.currentText().split(" · ")[0],
        ]
        folded = self.input_controls.isHidden()
        if hasattr(self, "folded_bar"):
            self.folded_bar.setVisible(folded)
            if folded and self.folded_bar.layout() is not None:
                self.folded_bar.layout().activate()
        self.summary.setVisible(folded)
        self.summary.setText("  ·  ".join(parts))
        self._sync_pipeline_chips()

    def set_layout(self, mode, remember=False):
        mode = mode if mode in self.layout_buttons else "dual"
        is_stage = mode == "stage"
        self.transcripts.setVisible(not is_stage)
        self.stage_panel.setVisible(is_stage)
        if not is_stage:
            self.transcripts.setOrientation(
                Qt.Orientation.Horizontal if mode == "dual" else Qt.Orientation.Vertical
            )
            self.translated_panel.setVisible(mode != "preview")
        self.layout_buttons[mode].setChecked(True)
        if any(c.text for c in self.lines.values()):
            self.render_transcript()
        else:
            self.render_empty_states()
        QTimer.singleShot(0, self._finish_transcript_layout)
        if remember:
            self.remember(transcript_layout=mode)

    def _finish_transcript_layout(self):
        # Wrapping can change the scroll range even when the HTML is unchanged.
        if not self.stage_panel.isHidden():
            self.stage_view.scroll_to_latest()
            return
        self.transcripts.setSizes([10000, 10000])  # equal halves
        self.original.scroll_to_latest()
        if not self.translated_panel.isHidden():
            self.translated.scroll_to_latest()

    def on_level(self, value):
        self.meter.setValue(min(100, round(value * 500)))

    def render_empty_states(self):
        """Explain the blank panels: what to do next, or what KOEHA is waiting for."""
        if any(c.text for c in self.lines.values()):
            return
        hints = {
            "READY": ("Waiting for audio", "Press Start Live or Ctrl+Enter to begin"),
            "LOADING": ("Loading recognition model", "The first start can take a minute"),
            "LIVE": ("Listening", "Speak, or play audio on this computer"),
            "STOPPING": ("Finishing", "Processing the last audio"),
        }
        title, hint = hints.get(self.phase, ("Working", ""))
        placeholder = _obsidian_empty_html(title, hint)
        self.original.show_html(placeholder)
        self.stage_view.show_html(placeholder)
        translation_off = self.target.currentData() == "off"
        self.translated.show_html(
            _obsidian_empty_html(
                "Translation is off" if translation_off else "Translation",
                "Choose a target language in Configure"
                if translation_off
                else "Finalized translations appear here",
            )
        )

    def _sync_live_controls(self):
        locked = self.active
        can_switch_audio = (not self.active) or (self.phase != "STOPPING")
        self.audio_input_panel.setEnabled(can_switch_audio)
        self.recognition_panel.setEnabled(not locked)
        for widget in (self.provider, self.target, self.live_translation_model, self.live_translation_load):
            widget.setEnabled(not locked)
        self.mode.setEnabled(not locked)
        self.mode.setVisible(not locked)

    def on_running(self, active):
        self.active = active
        self.start_button.setEnabled(True)
        self.start_button.setText(tr("Stop" if active else "Start Live"))
        self.start_button.setIcon(icon("stop" if active else "live", "#fecdd3" if active else "#071f18"))
        # Stop is a different kind of action, so it gets its own colour rather than reusing the primary.
        self.start_button.setObjectName("stop" if active else "primary")
        self.start_button.style().unpolish(self.start_button)
        self.start_button.style().polish(self.start_button)
        self._sync_live_controls()
        if active:
            # Fold the setup away so the transcript gets the room; restore the user's choice afterwards.
            self.setup_was_open = self.setup_button.isChecked()
            self.setup_button.setChecked(False)
            self.level_widget.setVisible(self.workspace_width() >= 860)
            self.banner.hide()
            self.lines.clear()
            self.stability.clear()
            self.overlay_playback.reset()
            self.overlay_playback.configure(**self.overlay_playback_config())
            self.overlay.set_caption("", "")
            if self.controller.settings.overlay_auto_open and not self.overlay.isVisible():
                self.overlay.show()
                self.overlay_button.setChecked(True)
        else:
            self.level_widget.setVisible(False)
            self.clear_live_overlay()
            if getattr(self, "setup_was_open", False):
                self.setup_button.setChecked(True)
        self.refresh_models()
        self.render_empty_states()

    def on_status(self, status):
        phase = phase_for(status)
        if phase != self.phase:
            self.phase_started = time.monotonic()
        changed = phase != self.phase
        self.phase, self.status_text = phase, status
        self.state_label.setText(phase)
        self.state_label.setToolTip(tr(status))
        self.state_dot.setStyleSheet(f"color:{PHASE_COLORS[phase]}; font-size:11px;")
        self.state_pulse.set_active(phase != "READY")
        if changed and self.active:
            self._sync_live_controls()
            if phase == "STOPPING":
                self.clear_live_overlay()
            elif phase == "LIVE" and hasattr(self, "refresh_vram_telemetry"):
                self.refresh_vram_telemetry()
        self.show_elapsed()
        self.update_activity()
        if changed:
            self.render_empty_states()

    def show_elapsed(self):
        """Long waits (model loading and stopping) show how long they have taken."""
        message = tr(self.status_text)
        timed = self.phase in TIMED_PHASES
        elapsed = format_clock(time.monotonic() - self.phase_started) if timed else ""
        if timed:
            message += f"  ·  {elapsed}"
        self.state_time.setText(elapsed)
        self.state_time.setVisible(timed)
        self.statusBar().showMessage(message)

    def visible_captions(self):
        return [
            caption
            for caption in sorted(self.lines.values(), key=lambda c: c.id)
            if caption.text or caption.translation or caption.translation_error
        ][-10:]

    def render_transcript(self):
        """Render the latest captions across Original, Translation, and Focus Stage views."""
        visible = self.visible_captions()
        if not any(c.text for c in visible):
            self.render_empty_states()
            return
        translation_off = self.target.currentData() == "off"

        def block(c, translated=False):
            text = c.translation if translated else c.text
            if translated and c.translation_error:
                text = "Translation failed: " + c.translation_error
            if not text:
                return ""
            is_draft = not c.final
            ts = format_clock(c.start)
            marker = "" if c.final else tr(" · live preview")
            marker_html = (
                f"<span style='color:{'#38BDF8' if translated else '#34D399'};'>{html.escape(marker)}</span>"
                if marker
                else ""
            )
            meta = (
                f"<div style='font-family:\"Cascadia Mono\",\"Consolas\",monospace;"
                f"font-size:12px;color:#768396;margin-bottom:3px;'>{ts}{marker_html}</div>"
            )
            rendered = html.escape(text)
            if is_draft and not translated and c.id in self.stability:
                stable = self.stability[c.id].stable
                if stable and text.startswith(stable):
                    rendered = (
                        f"<span style='color:#ECEEF2;'>{html.escape(stable)}</span>"
                        f"<span style='color:#34D399;'>{html.escape(text[len(stable):])}</span>"
                    )
            body_color = "#FECDD3" if (translated and c.translation_error) else (
                "#ECEEF2" if c.final or not translated else "#BAE6FD"
            )
            body = f"<div style='font-size:16px;line-height:1.45;color:{body_color};'>{rendered}</div>"
            if is_draft:
                border_color = "#38BDF8" if translated else "#34D399"
                return (
                    "<table width='100%' cellspacing='0' cellpadding='0' border='0' "
                    "style='margin:0 0 10px 0;'>"
                    f"<tr><td style='border-left:3px solid {border_color};"
                    f"background-color:#111318;padding:7px 11px;'>{meta}{body}</td></tr></table>"
                )
            return f"<div style='margin:0 0 12px 0;padding:2px 0;'>{meta}{body}</div>"

        if self.stage_panel.isHidden():
            self.original.show_html("".join(block(c) for c in visible))
            if not self.translated_panel.isHidden():
                self.translated.show_html(
                    "".join(block(c, True) for c in visible)
                    or _obsidian_empty_html(
                        "Translation is off" if translation_off else "Translating…",
                        "Choose a target language in Configure"
                        if translation_off
                        else "Finalized translations appear here",
                    )
                )
        else:
            stage_lines = [c for c in visible if c.text][-5:]
            stage_parts = []
            for earlier in stage_lines[:-1]:
                ts = format_clock(earlier.start)
                orig = html.escape(earlier.text)
                trans = ""
                if earlier.translation_error:
                    trans = f"<div style='font-size:14px;color:#FDA4AF;margin-top:2px;'>{html.escape('Translation failed: ' + earlier.translation_error)}</div>"
                elif earlier.translation and not translation_off:
                    trans = f"<div style='font-size:15px;color:#8E9BAE;margin-top:2px;'>{html.escape(earlier.translation)}</div>"
                stage_parts.append(
                    "<div style='margin:0 0 14px 0;padding:0 12px;'>"
                    f"<div style='font-family:\"Cascadia Mono\",\"Consolas\",monospace;font-size:11px;color:#556070;'>{ts}</div>"
                    f"<div style='font-size:13px;color:#768396;margin-top:2px;'>{orig}</div>"
                    f"{trans}</div>"
                )
            if stage_lines:
                latest = stage_lines[-1]
                ts = format_clock(latest.start)
                live_tag = (
                    f"<span style='color:#34D399;'>{html.escape(tr(' · live preview'))}</span>"
                    if not latest.final
                    else ""
                )
                orig_text = html.escape(latest.text)
                if latest.translation_error:
                    primary_block = (
                        f"<div style='font-size:15px;color:#A9B4C4;margin-top:6px;'>{orig_text}</div>"
                        f"<div style='font-size:18px;font-weight:600;color:#FECDD3;margin-top:6px;'>"
                        f"{html.escape('Translation failed: ' + latest.translation_error)}</div>"
                    )
                elif latest.translation and not translation_off:
                    primary_block = (
                        f"<div style='font-size:15px;color:#A9B4C4;margin-top:6px;'>{orig_text}</div>"
                        f"<div style='font-size:22px;font-weight:600;line-height:1.4;color:#ECEEF2;margin-top:6px;'>"
                        f"{html.escape(latest.translation)}</div>"
                    )
                elif not translation_off:
                    primary_block = (
                        f"<div style='font-size:20px;font-weight:600;line-height:1.4;color:#ECEEF2;margin-top:6px;'>"
                        f"{orig_text}</div>"
                        f"<div style='font-size:13px;color:#768396;margin-top:4px;'>{html.escape(tr('Translating…'))}</div>"
                    )
                else:
                    primary_block = (
                        f"<div style='font-size:21px;font-weight:600;line-height:1.4;color:#ECEEF2;margin-top:6px;'>"
                        f"{orig_text}</div>"
                    )
                stage_parts.append(
                    "<table width='100%' cellspacing='0' cellpadding='0' border='0' style='margin-top:6px;'>"
                    "<tr><td style='border-left:3px solid #34D399;background-color:#111318;padding:14px 18px;'>"
                    f"<div style='font-family:\"Cascadia Mono\",\"Consolas\",monospace;font-size:12px;color:#768396;'>"
                    f"{ts}{live_tag}</div>"
                    f"{primary_block}</td></tr></table>"
                )
            self.stage_view.show_html("".join(stage_parts))

    def on_caption(self, incoming):
        caption = merge_caption(self.lines.get(incoming.id), incoming)
        if caption is None:
            return
        self.lines[caption.id] = caption
        # A translation echoes the source. Only independent recognition previews confirm a prefix.
        is_translation = incoming.translated_source or incoming.translation or incoming.translation_error
        if not incoming.final and not is_translation:
            self.stability.setdefault(caption.id, StableText()).update(caption.text)
        if len(self.lines) > 200:
            old = min(self.lines)
            self.lines.pop(old, None)
            self.stability.pop(old, None)
        self.render_transcript()
        if self.active and self.phase != "STOPPING":
            if caption.text or caption.translation or caption.translation_error:
                stable = self.stability[caption.id].stable if caption.id in self.stability else ""
                self.overlay_playback.receive(caption, stable=stable)
            else:
                self.overlay_playback.discard(caption.id, final=caption.final)
