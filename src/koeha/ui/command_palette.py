"""Ctrl+K Command Palette modal dialog for Obsidian Linear shell."""
from collections.abc import Callable
from dataclasses import dataclass

from PySide6.QtCore import QEvent, QSize, Qt
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from koeha.core.i18n import tr
from koeha.core.settings import MUSIC_VOCAL_VAD, SPEECH_VAD
from koeha.ui.icons import icon


@dataclass(frozen=True)
class CommandAction:
    title: str
    category: str
    shortcut: str = ""
    keywords: str = ""
    callback: Callable[[], None] | None = None

    def matches(self, query: str) -> bool:
        if not query:
            return True
        needle = query.strip().casefold()
        if not needle:
            return True
        haystack = f"{self.title} {self.category} {self.keywords}".casefold()
        return all(part in haystack for part in needle.split())


def _switch_voice_mode(window, mode_id: str) -> None:
    if hasattr(window, "vad_profile"):
        idx = window.vad_profile.findData(mode_id)
        if idx >= 0:
            window.vad_profile.setCurrentIndex(idx)
    window.navigate(0)


def _switch_prompt_profile(window, profile) -> None:
    if hasattr(window, "prompt_style"):
        idx = window.prompt_style.findData(profile.id)
        if idx >= 0:
            window.prompt_style.setCurrentIndex(idx)
            return
    if hasattr(window, "prompt_profiles"):
        window.prompt_profiles.select_profile(profile.id)
    if hasattr(window, "apply_live_translation_style"):
        window.apply_live_translation_style(profile)


def build_window_actions(window) -> list[CommandAction]:
    """Collect real workspace actions and saved prompt profiles for the command palette."""
    live_title = tr("Stop Live Transcription") if getattr(window, "active", False) else tr("Start Live Transcription")
    overlay_visible = hasattr(window, "overlay") and window.overlay.isVisible()
    overlay_title = tr("Hide Floating Subtitle Overlay") if overlay_visible else tr("Show Floating Subtitle Overlay")
    sidebar_collapsed = hasattr(window, "sidebar") and window.sidebar.collapsed
    sidebar_title = tr("Expand Sidebar") if sidebar_collapsed else tr("Collapse Sidebar")

    actions = [
        CommandAction(
            title=live_title,
            category=tr("Live"),
            shortcut="Ctrl+Enter",
            keywords="live start stop transcription capture",
            callback=window.toggle_live,
        ),
        CommandAction(
            title=tr("Switch Voice Mode → Speech (Dialogue)"),
            category=tr("Voice"),
            shortcut="Speech",
            keywords="vad speech dialogue voice mode",
            callback=lambda: _switch_voice_mode(window, SPEECH_VAD),
        ),
        CommandAction(
            title=tr("Switch Voice Mode → Music / Vocal"),
            category=tr("Voice"),
            shortcut="Music",
            keywords="vad music vocal singing karaoke kim vocal",
            callback=lambda: _switch_voice_mode(window, MUSIC_VOCAL_VAD),
        ),
        CommandAction(
            title=overlay_title,
            category=tr("Overlay"),
            shortcut="Overlay",
            keywords="floating subtitle caption overlay toggle",
            callback=window.toggle_overlay,
        ),
        CommandAction(
            title=tr("Go to Live Transcription"),
            category=tr("Navigate"),
            shortcut="Live",
            keywords="navigate page live transcript",
            callback=lambda: window.navigate(0),
        ),
        CommandAction(
            title=tr("Go to Models"),
            category=tr("Navigate"),
            shortcut="Models",
            keywords="navigate page models download cohere whisper gemma",
            callback=lambda: window.navigate(1),
        ),
        CommandAction(
            title=tr("Go to Overlay Studio"),
            category=tr("Navigate"),
            shortcut="Overlay",
            keywords="navigate page overlay studio style",
            callback=lambda: window.navigate(2),
        ),
        CommandAction(
            title=tr("Go to Sessions"),
            category=tr("Navigate"),
            shortcut="Sessions",
            keywords="navigate page sessions history export",
            callback=lambda: window.navigate(3),
        ),
        CommandAction(
            title=tr("Go to Settings"),
            category=tr("Navigate"),
            shortcut="Settings",
            keywords="navigate page settings preferences",
            callback=lambda: window.navigate(4),
        ),
        CommandAction(
            title=sidebar_title,
            category=tr("View"),
            shortcut="Ctrl+B",
            keywords="sidebar rail collapse expand toggle",
            callback=lambda: window.sidebar.set_collapsed(not window.sidebar.collapsed),
        ),
        CommandAction(
            title=tr("Manage Prompt Profiles"),
            category=tr("Prompts"),
            shortcut="Prompts",
            keywords="edit prompts settings library",
            callback=(window.show_prompt_settings if hasattr(window, "show_prompt_settings")
                      else lambda: window.navigate(4)),
        ),
    ]

    profiles = []
    active_id = window.controller.settings.prompt_profile
    if hasattr(window, "prompt_profiles"):
        profiles = list(window.prompt_profiles.profiles)
        active_id = window.prompt_profiles.active_id
    elif hasattr(window, "controller"):
        profiles = list(window.controller.settings.prompt_profiles)

    sorted_profiles = sorted(profiles, key=lambda p: not bool(getattr(p, "pinned", False)))
    for profile in sorted_profiles:
        name = profile.name or tr("Unnamed profile")
        pin_prefix = "★ " if getattr(profile, "pinned", False) else ""
        actions.append(
            CommandAction(
                title=f"{tr('Switch Prompt')} → {pin_prefix}{name}",
                category=tr("Prompt"),
                shortcut=tr("Active") if profile.id == active_id else "",
                keywords=f"prompt profile {name} {profile.context} {profile.glossary}",
                callback=lambda p=profile: _switch_prompt_profile(window, p),
            )
        )
    return actions


class CommandPalette(QDialog):
    """Frameless centered command palette with real-time search and keyboard navigation."""

    def __init__(self, actions: list[CommandAction] | None = None, parent=None):
        super().__init__(parent)
        self.setObjectName("commandPalette")
        self.setModal(True)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.Dialog
            | Qt.WindowType.NoDropShadowWindowHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self._actions: list[CommandAction] = list(actions or [])
        self._filtered: list[CommandAction] = []
        self.last_executed: CommandAction | None = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        self.frame = QFrame(self)
        self.frame.setObjectName("popover")
        self.frame.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.frame.setFixedWidth(540)
        outer.addWidget(self.frame)

        layout = QVBoxLayout(self.frame)
        layout.setContentsMargins(12, 12, 12, 10)
        layout.setSpacing(8)

        search_row = QHBoxLayout()
        search_row.setSpacing(8)
        search_icon = QLabel()
        search_icon.setPixmap(icon("search", "#768396", size=16).pixmap(16, 16))
        search_row.addWidget(search_icon)

        self.search_input = QLineEdit()
        self.search_input.setObjectName("searchInput")
        self.search_input.setPlaceholderText(tr("Type a command or prompt profile…"))
        self.search_input.textChanged.connect(self.filter_actions)
        self.search_input.installEventFilter(self)
        search_row.addWidget(self.search_input, 1)

        esc_btn = QPushButton("ESC")
        esc_btn.setObjectName("cmdBtn")
        esc_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        esc_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        esc_btn.clicked.connect(self.reject)
        search_row.addWidget(esc_btn)
        layout.addLayout(search_row)

        self.action_list = QListWidget()
        self.action_list.setObjectName("promptList")
        self.action_list.setStyleSheet("QListWidget#promptList::item { padding: 4px 8px; }")
        self.action_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.action_list.setMaximumHeight(340)
        self.action_list.itemClicked.connect(self._on_item_activated)
        self.action_list.itemActivated.connect(self._on_item_activated)
        self.action_list.installEventFilter(self)
        layout.addWidget(self.action_list)

        self.empty_label = QLabel(tr("No matching commands"))
        self.empty_label.setObjectName("muted")
        self.empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_label.setContentsMargins(8, 18, 8, 18)
        self.empty_label.hide()
        layout.addWidget(self.empty_label)

        footer = QHBoxLayout()
        footer.setContentsMargins(4, 2, 4, 0)
        hint = QLabel(tr("↑↓ Navigate   ↵ Run   Esc Close"))
        hint.setObjectName("caption")
        footer.addWidget(hint)
        footer.addStretch()
        layout.addLayout(footer)

        self.set_actions(self._actions)

    def set_actions(self, actions: list[CommandAction]) -> None:
        self._actions = list(actions)
        self.filter_actions(self.search_input.text())

    def filter_actions(self, query: str) -> None:
        self._filtered = [action for action in self._actions if action.matches(query)]
        self.action_list.clear()
        for action in self._filtered:
            item = QListWidgetItem()
            row = self._row_widget(action)
            item.setData(Qt.ItemDataRole.UserRole, action)
            item.setData(Qt.ItemDataRole.AccessibleTextRole, action.title)
            item.setSizeHint(QSize(0, max(44, row.sizeHint().height() + 12)))
            self.action_list.addItem(item)
            self.action_list.setItemWidget(item, row)
        has_items = bool(self._filtered)
        self.action_list.setVisible(has_items)
        self.empty_label.setVisible(not has_items)
        if has_items:
            self.action_list.setCurrentRow(0)
        self.adjustSize()

    @staticmethod
    def _row_widget(action: CommandAction) -> QWidget:
        row = QWidget()
        row.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        layout = QHBoxLayout(row)
        layout.setContentsMargins(6, 0, 6, 0)
        layout.setSpacing(8)
        title = QLabel(action.title)
        title.setStyleSheet("color:#ECEEF2; font-size:13px;")
        layout.addWidget(title, 1, Qt.AlignmentFlag.AlignVCenter)
        if action.category:
            cat = QLabel(action.category)
            cat.setObjectName("badgeMuted")
            cat.setStyleSheet(
                "background:#14171F; color:#A9B4C4; border:1px solid #1E222B; "
                "border-radius:8px; padding:1px 7px; font-size:11px; font-weight:500;"
            )
            layout.addWidget(cat, 0, Qt.AlignmentFlag.AlignVCenter)
        if action.shortcut:
            kbd = QLabel(action.shortcut)
            kbd.setObjectName("mono")
            kbd.setStyleSheet(
                "background:#0A0B0E; color:#A9B4C4; border:1px solid #2B313E; "
                "border-radius:5px; padding:1px 6px; font-size:11px;"
            )
            layout.addWidget(kbd, 0, Qt.AlignmentFlag.AlignVCenter)
        return row

    def visible_actions(self) -> list[CommandAction]:
        return list(self._filtered)

    def move_selection(self, delta: int) -> None:
        count = self.action_list.count()
        if count <= 0:
            return
        current = self.action_list.currentRow()
        if current < 0:
            current = 0
        nxt = (current + delta) % count
        self.action_list.setCurrentRow(nxt)

    def trigger_current(self) -> bool:
        item = self.action_list.currentItem()
        if item is None:
            return False
        return self._execute_item(item)

    def _on_item_activated(self, item: QListWidgetItem) -> None:
        self._execute_item(item)

    def _execute_item(self, item: QListWidgetItem) -> bool:
        action = item.data(Qt.ItemDataRole.UserRole)
        if not isinstance(action, CommandAction):
            return False
        self.last_executed = action
        self.accept()
        if action.callback is not None:
            action.callback()
        return True

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.KeyPress:
            key = event.key()
            if key == Qt.Key.Key_Down:
                self.move_selection(1)
                return True
            if key == Qt.Key.Key_Up:
                self.move_selection(-1)
                return True
            if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                if self.trigger_current():
                    return True
            if key == Qt.Key.Key_Escape:
                self.reject()
                return True
        return super().eventFilter(obj, event)

    def showEvent(self, event):
        super().showEvent(event)
        self._center_on_parent()
        self.search_input.setFocus()
        self.search_input.selectAll()

    def _center_on_parent(self) -> None:
        parent = self.parentWidget()
        if parent is None:
            return
        parent_rect = parent.frameGeometry()
        x = parent_rect.x() + (parent_rect.width() - self.width()) // 2
        y = parent_rect.y() + max(48, (parent_rect.height() - self.height()) // 5)
        self.move(x, y)
