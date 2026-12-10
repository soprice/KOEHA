"""Create, edit and select translation prompts separately from connection credentials."""
import uuid
from dataclasses import replace

from PySide6.QtCore import QSignalBlocker, QSize, Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QBoxLayout,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLayout,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from koeha.core.i18n import tr
from koeha.ui.components import card, label
from koeha.ui.widgets import ElidedComboBox


class PromptProfiles(QWidget):
    profilesChanged = Signal()
    profileSelected = Signal(object)
    saveRequested = Signal()

    _COMPACT_BREAKPOINT = 680
    _SIDEBAR_WIDTH = 216

    def __init__(self, settings):
        super().__init__()
        self.profiles = [replace(p) for p in settings.prompt_profiles]
        self.active_id = ""

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        layout.setSizeConstraint(QLayout.SizeConstraint.SetNoConstraint)
        profile_card, profile_layout = card()
        layout.addWidget(profile_card, 1)

        # Hidden combo kept synced so legacy callers and tests using .saved continue to work.
        self.saved = ElidedComboBox(self)
        self.saved.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.saved.setMinimumContentsLength(10)
        self.saved.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.saved.setAccessibleName(tr("Prompt profile"))
        self.saved.hide()
        self.saved.currentIndexChanged.connect(lambda: self.select_profile(self.saved.currentData()))

        self.split_layout = QBoxLayout(QBoxLayout.Direction.LeftToRight)
        self.split_layout.setContentsMargins(0, 0, 0, 0)
        self.split_layout.setSpacing(12)
        profile_layout.addLayout(self.split_layout, 1)

        # Left column: searchable, pin-sorted prompt library.
        self.library_pane = QWidget()
        self.library_pane.setFixedWidth(self._SIDEBAR_WIDTH)
        lib_layout = QVBoxLayout(self.library_pane)
        lib_layout.setContentsMargins(0, 0, 0, 0)
        lib_layout.setSpacing(8)

        lib_header = QHBoxLayout()
        lib_header.setContentsMargins(0, 0, 0, 0)
        lib_header.setSpacing(6)
        lib_title = label("Prompt Library", "panelTitle")
        self.count_badge = QLabel(str(len(self.profiles)))
        self.count_badge.setObjectName("badgeMuted")
        self.count_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lib_header.addWidget(lib_title, 1)
        lib_header.addWidget(self.count_badge)
        lib_layout.addLayout(lib_header)

        self.search_input = QLineEdit()
        self.search_input.setObjectName("searchInput")
        self.search_input.setPlaceholderText(tr("Search prompts…"))
        self.search_input.setClearButtonEnabled(True)
        self.search_input.setAccessibleName(tr("Search prompts"))
        self.search_input.textChanged.connect(self._on_search_changed)
        lib_layout.addWidget(self.search_input)

        self.profile_list = QListWidget()
        self.profile_list.setObjectName("promptList")
        self.profile_list.setAccessibleName(tr("Prompt profile"))
        self.profile_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.profile_list.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.profile_list.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.profile_list.currentItemChanged.connect(self._on_list_item_changed)
        lib_layout.addWidget(self.profile_list, 1)

        self.empty_search_label = label("No matching profiles", "muted")
        self.empty_search_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_search_label.hide()
        lib_layout.addWidget(self.empty_search_label)

        self.new_button = QPushButton(tr("+ New profile"))
        self.new_button.clicked.connect(self.new_profile)
        lib_layout.addWidget(self.new_button)
        self.split_layout.addWidget(self.library_pane)

        self.split_divider = QFrame()
        self.split_divider.setFixedWidth(1)
        self.split_divider.setStyleSheet("background: #1E222B; border: 0;")
        self.split_layout.addWidget(self.split_divider)

        # Right column: fixed-position spacious prompt editor.
        self.editor_pane = QWidget()
        editor_layout = QVBoxLayout(self.editor_pane)
        editor_layout.setContentsMargins(0, 0, 0, 0)
        editor_layout.setSpacing(10)

        toolbar = QHBoxLayout()
        toolbar.setContentsMargins(0, 0, 0, 0)
        toolbar.setSpacing(6)
        self.name = QLineEdit()
        self.name.setAccessibleName(tr("Profile name"))
        self.name.setPlaceholderText(tr("Profile name"))
        toolbar.addWidget(self.name, 1)

        self.pin_button = QPushButton("★")
        self.pin_button.setObjectName("pinBtn")
        self.pin_button.setCheckable(True)
        self.pin_button.setAccessibleName(tr("Pin profile"))
        self.pin_button.setToolTip(tr("Pin profile to top"))
        self.pin_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.pin_button.toggled.connect(self._on_pin_toggled)
        toolbar.addWidget(self.pin_button)

        self.duplicate_button = QPushButton(tr("Duplicate"))
        self.duplicate_button.setObjectName("ghost")
        self.duplicate_button.clicked.connect(self.duplicate_profile)
        toolbar.addWidget(self.duplicate_button)

        self.delete_button = QPushButton(tr("Delete"))
        self.delete_button.setObjectName("stop")
        self.delete_button.clicked.connect(self.delete_profile)
        toolbar.addWidget(self.delete_button)
        editor_layout.addLayout(toolbar)

        prompt_heading = label("System prompt", "panelTitle")
        editor_layout.addWidget(prompt_heading)

        prompt_help_text = (
            "Set rules, e.g. “Keep subtitles short.” Use {target_language} and {source_language} "
            "for languages set in Live."
        )
        editor_layout.addWidget(label(prompt_help_text, "muted"))

        self.chips_row = QBoxLayout(QBoxLayout.Direction.LeftToRight)
        self.chips_row.setContentsMargins(0, 0, 0, 0)
        self.chips_row.setSpacing(6)
        self.chips_row.addWidget(label("Insert:", "muted"))

        self.source_var_chip = QPushButton("{source_language}")
        self.source_var_chip.setObjectName("varChip")
        self.source_var_chip.setCursor(Qt.CursorShape.PointingHandCursor)
        self.source_var_chip.setToolTip(tr("Insert {source_language} at cursor"))
        self.source_var_chip.clicked.connect(lambda: self.insert_variable("{source_language}"))
        self.chips_row.addWidget(self.source_var_chip)

        self.target_var_chip = QPushButton("{target_language}")
        self.target_var_chip.setObjectName("varChip")
        self.target_var_chip.setCursor(Qt.CursorShape.PointingHandCursor)
        self.target_var_chip.setToolTip(tr("Insert {target_language} at cursor"))
        self.target_var_chip.clicked.connect(lambda: self.insert_variable("{target_language}"))
        self.chips_row.addWidget(self.target_var_chip)
        self.chips_row.addStretch(1)
        editor_layout.addLayout(self.chips_row)

        self.prompt = QPlainTextEdit()
        self.prompt.setAccessibleName(tr("System prompt"))
        self.prompt.setAccessibleDescription(tr(prompt_help_text))
        self.prompt.setMinimumHeight(140)
        prompt_heading.setBuddy(self.prompt)
        editor_layout.addWidget(self.prompt, 1)

        self.detail_fields = QBoxLayout(QBoxLayout.Direction.LeftToRight)
        self.detail_fields.setSpacing(12)
        editor_layout.addLayout(self.detail_fields)

        context_layout = QVBoxLayout()
        context_layout.setSpacing(4)
        self.detail_fields.addLayout(context_layout, 1)
        self.context = self._text_field(
            context_layout,
            "Scene context",
            "Optional background, e.g. two siblings are arguing.",
            84,
        )

        glossary_layout = QVBoxLayout()
        glossary_layout.setSpacing(4)
        self.detail_fields.addLayout(glossary_layout, 1)
        self.glossary = self._text_field(
            glossary_layout,
            "Glossary",
            "Preferred translations, one pair per line, e.g. 勇者 = Hero.",
            84,
        )

        self.split_layout.addWidget(self.editor_pane, 1)

        self.footer = QWidget()
        actions = QHBoxLayout(self.footer)
        actions.setContentsMargins(0, 0, 0, 0)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setObjectName("muted")
        actions.addWidget(self.status, 1)
        self.save_button = QPushButton(tr("Save translation prompts"))
        self.save_button.setObjectName("primary")
        self.save_button.clicked.connect(self.saveRequested.emit)
        actions.addWidget(self.save_button)

        self.name.textChanged.connect(self._edited)
        self.prompt.textChanged.connect(self._edited)
        self.context.textChanged.connect(self._on_detail_edited)
        self.glossary.textChanged.connect(self._on_detail_edited)
        self.select_profile(settings.prompt_profile)
        if self.active_id:
            active = next(p for p in self.profiles if p.id == self.active_id)
            self._set_status(
                tr("Active: {name}").format(name=active.name or tr("Unnamed profile")),
                "muted",
            )

    @staticmethod
    def _text_field(layout, title, help_text, height, *, expandable=False):
        heading = label(title, "panelTitle")
        edit = QPlainTextEdit()
        edit.setAccessibleName(tr(title))
        edit.setAccessibleDescription(tr(help_text))
        edit.setPlaceholderText(tr(help_text))
        heading.setBuddy(edit)
        layout.addWidget(heading)
        layout.addWidget(label(help_text, "muted"))
        if expandable:
            edit.setMinimumHeight(height)
            layout.addWidget(edit, 1)
        else:
            edit.setFixedHeight(height)
            layout.addStretch()
            layout.addWidget(edit)
        return edit

    def minimumSizeHint(self):
        hint = super().minimumSizeHint()
        return QSize(min(hint.width(), 440), hint.height())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        compact = event.size().width() < self._COMPACT_BREAKPOINT
        if compact:
            self.split_layout.setDirection(QBoxLayout.Direction.TopToBottom)
            self.library_pane.setMinimumWidth(0)
            self.library_pane.setMaximumWidth(16777215)
            self.library_pane.setMaximumHeight(220)
            self.split_divider.setMinimumWidth(0)
            self.split_divider.setMaximumWidth(16777215)
            self.split_divider.setFixedHeight(1)
            self.detail_fields.setDirection(QBoxLayout.Direction.TopToBottom)
        else:
            self.split_layout.setDirection(QBoxLayout.Direction.LeftToRight)
            self.library_pane.setFixedWidth(self._SIDEBAR_WIDTH)
            self.library_pane.setMaximumHeight(16777215)
            self.split_divider.setMinimumHeight(0)
            self.split_divider.setMaximumHeight(16777215)
            self.split_divider.setFixedWidth(1)
            self.detail_fields.setDirection(QBoxLayout.Direction.LeftToRight)

    @staticmethod
    def _is_pinned(profile) -> bool:
        return bool(getattr(profile, "pinned", False))

    def _matches_query(self, profile, query: str) -> bool:
        if not query:
            return True
        return (
            query in (profile.name or "").casefold()
            or query in (getattr(profile, "context", "") or "").casefold()
            or query in (getattr(profile, "glossary", "") or "").casefold()
        )

    def _visible_profiles(self):
        query = self.search_input.text().strip().casefold()
        filtered = [p for p in self.profiles if self._matches_query(p, query)]
        return sorted(filtered, key=lambda p: not self._is_pinned(p)), query

    def _populate_list(self):
        visible, query = self._visible_profiles()
        with QSignalBlocker(self.profile_list):
            self.profile_list.clear()
            selected_row = -1
            for index, profile in enumerate(visible):
                display_name = profile.name or tr("Unnamed profile")
                label_text = f"★ {display_name}" if self._is_pinned(profile) else display_name
                item = QListWidgetItem(label_text)
                item.setData(Qt.ItemDataRole.UserRole, profile.id)
                item.setToolTip(display_name)
                self.profile_list.addItem(item)
                if profile.id == self.active_id:
                    selected_row = index
            self.profile_list.setCurrentRow(selected_row)
        self.empty_search_label.setVisible(len(visible) == 0)
        if query:
            self.count_badge.setText(f"{len(visible)}/{len(self.profiles)}")
        else:
            self.count_badge.setText(str(len(self.profiles)))

    def _on_search_changed(self, _text):
        self._stash()
        self._populate_list()

    def _on_list_item_changed(self, current, _previous):
        if current is None:
            return
        profile_id = current.data(Qt.ItemDataRole.UserRole)
        if profile_id:
            self.select_profile(profile_id)

    def _on_pin_toggled(self, checked: bool):
        if not self.active_id:
            return
        self._stash()
        profile = next(p for p in self.profiles if p.id == self.active_id)
        profile.pinned = bool(checked)
        self.pin_button.setToolTip(tr("Unpin profile") if profile.pinned else tr("Pin profile to top"))
        self._mark_edited()
        self._refresh()

    def insert_variable(self, token: str):
        cursor = self.prompt.textCursor()
        cursor.insertText(token)
        self.prompt.setTextCursor(cursor)
        self.prompt.setFocus()

    def _set_status(self, text: str, kind: str):
        self.status.setText(text)
        if self.status.objectName() != kind:
            self.status.setObjectName(kind)
            self.status.style().unpolish(self.status)
            self.status.style().polish(self.status)

    def _stash(self):
        if self.active_id:
            profile = next(p for p in self.profiles if p.id == self.active_id)
            profile.name = self.name.text().strip()
            profile.system_prompt = self.prompt.toPlainText()
            profile.context = self.context.toPlainText()
            profile.glossary = self.glossary.toPlainText()

    def _refresh(self):
        with QSignalBlocker(self.saved):
            self.saved.clear()
            for profile in self.profiles:
                self.saved.addItem(profile.name or tr("Unnamed profile"), profile.id)
            self.saved.setCurrentIndex(self.saved.findData(self.active_id))
        self.saved.setToolTip(self.saved.currentText())
        self._populate_list()
        self.delete_button.setEnabled(len(self.profiles) > 1)
        self.profilesChanged.emit()

    def select_profile(self, profile_id):
        if profile_id == self.active_id or not any(p.id == profile_id for p in self.profiles):
            return
        if self.active_id:
            self._mark_edited()
        self._stash()
        self.active_id = profile_id
        profile = next(p for p in self.profiles if p.id == profile_id)
        with (
            QSignalBlocker(self.name),
            QSignalBlocker(self.prompt),
            QSignalBlocker(self.context),
            QSignalBlocker(self.glossary),
            QSignalBlocker(self.pin_button),
        ):
            pinned = self._is_pinned(profile)
            self.name.setText(profile.name)
            self.prompt.setPlainText(profile.system_prompt)
            self.context.setPlainText(getattr(profile, "context", ""))
            self.glossary.setPlainText(getattr(profile, "glossary", ""))
            self.pin_button.setChecked(pinned)
            self.pin_button.setToolTip(tr("Unpin profile") if pinned else tr("Pin profile to top"))
        self._refresh()
        self.profileSelected.emit(profile)

    def _edited(self):
        self._stash()
        self._mark_edited()
        self._refresh()

    def _on_detail_edited(self):
        self._stash()
        self._mark_edited()
        if self.search_input.text().strip():
            self._populate_list()

    def _mark_edited(self):
        self._set_status(tr("Unsaved prompt changes"), "warning")

    def _unique_name(self, base: str, *, suffix_template: str) -> str:
        names = {p.name.casefold() for p in self.profiles}
        candidate = base
        suffix = 2
        while candidate.casefold() in names:
            candidate = suffix_template.format(base=base, n=suffix)
            suffix += 1
        return candidate

    def _append_and_select(self, profile):
        self.profiles.append(profile)
        query = self.search_input.text().strip().casefold()
        if query and not self._matches_query(profile, query):
            with QSignalBlocker(self.search_input):
                self.search_input.clear()
        self.select_profile(profile.id)
        self._mark_edited()
        self.name.setFocus()
        self.name.selectAll()

    def new_profile(self):
        self._stash()
        selected = next(p for p in self.profiles if p.id == self.active_id)
        name = self._unique_name(tr("New translation style"), suffix_template="{base} {n}")
        profile = replace(selected, id=uuid.uuid4().hex, name=name, pinned=False)
        self._append_and_select(profile)

    def duplicate_profile(self):
        self._stash()
        selected = next(p for p in self.profiles if p.id == self.active_id)
        base_name = selected.name or tr("Unnamed profile")
        copy_base = f"{base_name} (copy)"
        if copy_base.casefold() in {p.name.casefold() for p in self.profiles}:
            name = self._unique_name(base_name, suffix_template="{base} (copy {n})")
        else:
            name = copy_base
        profile = replace(selected, id=uuid.uuid4().hex, name=name, pinned=False)
        self._append_and_select(profile)

    def delete_profile(self):
        if len(self.profiles) <= 1:
            return
        self.profiles = [p for p in self.profiles if p.id != self.active_id]
        self.active_id = ""
        self.select_profile(self.profiles[0].id)
        self._mark_edited()

    def settings_patch(self):
        self._stash()
        return dict(prompt_profile=self.active_id, prompt_profiles=[replace(p) for p in self.profiles])

    def committed(self):
        self._set_status(tr("Translation prompts saved"), "muted")
