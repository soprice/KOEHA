"""Searchable quick prompt picker popover for the Live pipeline ribbon."""
from PySide6.QtCore import QPoint, QSize, Qt, Signal
from PySide6.QtGui import QColor, QGuiApplication, QKeyEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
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

ROLE_PROFILE_ID = Qt.ItemDataRole.UserRole
ROLE_IS_HEADER = Qt.ItemDataRole.UserRole + 1


class QuickPromptPicker(QWidget):
    """Frameless searchable popup for switching prompt profiles from the Live page."""

    profileChosen = Signal(str)
    manageRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("popover")
        self.setWindowFlags(
            Qt.WindowType.Popup
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.NoDropShadowWindowHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setFixedWidth(332)
        self._profiles = []
        self._active_id = ""

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self._card = QFrame(self)
        self._card.setObjectName("popover")
        outer.addWidget(self._card)

        root = QVBoxLayout(self._card)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        self.search_input = QLineEdit()
        self.search_input.setObjectName("searchInput")
        self.search_input.setClearButtonEnabled(True)
        self.search_input.setAccessibleName(tr("Search prompt styles"))
        self.search_input.textChanged.connect(self.filter_profiles)
        self.search_input.installEventFilter(self)
        root.addWidget(self.search_input)

        self.prompt_list = QListWidget()
        self.prompt_list.setObjectName("promptList")
        self.prompt_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.prompt_list.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.prompt_list.setMinimumHeight(140)
        self.prompt_list.setMaximumHeight(272)
        self.prompt_list.setSpacing(2)
        self.prompt_list.itemClicked.connect(self._activate_item)
        self.prompt_list.itemActivated.connect(self._activate_item)
        root.addWidget(self.prompt_list)

        footer = QHBoxLayout()
        footer.setContentsMargins(2, 2, 2, 0)
        footer.setSpacing(8)
        self.manage_button = QPushButton(tr("Manage all prompts →"))
        self.manage_button.setObjectName("link")
        self.manage_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.manage_button.clicked.connect(self._on_manage)
        footer.addWidget(self.manage_button)
        footer.addStretch(1)
        self.count_label = QLabel()
        self.count_label.setObjectName("mono")
        footer.addWidget(self.count_label)
        root.addLayout(footer)

    def set_profiles(self, profiles, active_id: str = ""):
        """Load prompt profiles and reset the search query."""
        self._profiles = list(profiles)
        self._active_id = active_id or ""
        self.search_input.setPlaceholderText(
            tr("Search {count} prompt styles…").format(count=len(self._profiles))
        )
        self.count_label.setText(str(len(self._profiles)))
        if self.search_input.text():
            self.search_input.clear()
        else:
            self.filter_profiles("")

    def filter_profiles(self, query: str = ""):
        """Filter and re-group prompt items with pinned favorites sorted first."""
        q = (query or "").strip().casefold()
        indexed = list(enumerate(self._profiles))
        if q:
            indexed = [
                (idx, p)
                for idx, p in indexed
                if q in (p.name or "").casefold()
                or q in (getattr(p, "context", "") or "").casefold()
                or q in (getattr(p, "glossary", "") or "").casefold()
            ]
        pinned = [(idx, p) for idx, p in indexed if bool(getattr(p, "pinned", False))]
        regular = [(idx, p) for idx, p in indexed if not bool(getattr(p, "pinned", False))]

        self.prompt_list.clear()
        active_row = -1

        if pinned:
            self._add_header(tr("★ Pinned"))
            for _, profile in pinned:
                row = self._add_profile_item(profile, pinned=True)
                if profile.id == self._active_id:
                    active_row = row

        if regular:
            header_text = (
                tr("All prompts ({count})").format(count=len(regular))
                if pinned
                else tr("Prompt styles ({count})").format(count=len(regular))
            )
            self._add_header(header_text)
            for _, profile in regular:
                row = self._add_profile_item(profile, pinned=False)
                if profile.id == self._active_id:
                    active_row = row

        if not pinned and not regular:
            empty = QListWidgetItem(tr("No matching prompt styles"))
            empty.setFlags(Qt.ItemFlag.NoItemFlags)
            empty.setData(ROLE_IS_HEADER, True)
            empty.setForeground(QColor("#768396"))
            self.prompt_list.addItem(empty)
        elif active_row >= 0:
            self.prompt_list.setCurrentRow(active_row)
            if active_row <= 5:
                self.prompt_list.scrollToTop()
        else:
            self._select_first_profile()
            self.prompt_list.scrollToTop()

    def _add_header(self, title: str):
        item = QListWidgetItem(title)
        item.setFlags(Qt.ItemFlag.NoItemFlags)
        item.setData(ROLE_IS_HEADER, True)
        item.setSizeHint(QSize(0, 26))
        font = item.font()
        font.setPointSize(9)
        font.setBold(True)
        item.setFont(font)
        item.setForeground(QColor("#768396"))
        self.prompt_list.addItem(item)

    def _add_profile_item(self, profile, *, pinned: bool) -> int:
        name = profile.name or tr("Unnamed profile")
        prefix = "★  " if pinned else ""
        item = QListWidgetItem(f"{prefix}{name}")
        item.setData(ROLE_PROFILE_ID, profile.id)
        item.setData(ROLE_IS_HEADER, False)
        if profile.id == self._active_id:
            font = item.font()
            font.setBold(True)
            item.setFont(font)
        tooltip_parts = [name]
        context = (getattr(profile, "context", "") or "").strip()
        glossary = (getattr(profile, "glossary", "") or "").strip()
        if context:
            tooltip_parts.append(context)
        if glossary:
            tooltip_parts.append(glossary.splitlines()[0])
        item.setToolTip("\n".join(tooltip_parts))
        self.prompt_list.addItem(item)
        return self.prompt_list.count() - 1

    def _select_first_profile(self):
        for row in range(self.prompt_list.count()):
            item = self.prompt_list.item(row)
            if item and not item.data(ROLE_IS_HEADER):
                self.prompt_list.setCurrentRow(row)
                return

    def _move_selection(self, delta: int):
        count = self.prompt_list.count()
        if count == 0:
            return
        row = self.prompt_list.currentRow()
        for _ in range(count):
            row = (row + delta) % count
            item = self.prompt_list.item(row)
            if item and not item.data(ROLE_IS_HEADER):
                self.prompt_list.setCurrentRow(row)
                return

    def _activate_item(self, item: QListWidgetItem | None):
        if item is None or item.data(ROLE_IS_HEADER):
            return
        profile_id = item.data(ROLE_PROFILE_ID)
        if profile_id:
            self.hide()
            self.profileChosen.emit(profile_id)

    def _on_manage(self):
        self.hide()
        self.manageRequested.emit()

    def show_near(self, anchor):
        """Position the popup cleanly beneath the anchor widget within screen bounds."""
        self.adjustSize()
        pos = anchor.mapToGlobal(QPoint(0, anchor.height() + 6))
        screen = anchor.screen() or QGuiApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            if pos.x() + self.width() > avail.right():
                pos.setX(max(avail.left() + 8, avail.right() - self.width() - 8))
            if pos.y() + self.height() > avail.bottom():
                above = anchor.mapToGlobal(QPoint(0, -self.height() - 6))
                pos.setY(max(avail.top() + 8, above.y()))
        self.move(pos)
        self.show()
        if self.prompt_list.currentRow() <= 5:
            self.prompt_list.scrollToTop()
        self.search_input.setFocus()

    def eventFilter(self, obj, event):
        if obj is self.search_input and isinstance(event, QKeyEvent) and event.type() == QKeyEvent.Type.KeyPress:
            key = event.key()
            if key == Qt.Key.Key_Down:
                self._move_selection(1)
                return True
            if key == Qt.Key.Key_Up:
                self._move_selection(-1)
                return True
            if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                current = self.prompt_list.currentItem()
                if current is None or current.data(ROLE_IS_HEADER):
                    self._select_first_profile()
                    current = self.prompt_list.currentItem()
                self._activate_item(current)
                return True
            if key == Qt.Key.Key_Escape:
                self.hide()
                return True
        return super().eventFilter(obj, event)
