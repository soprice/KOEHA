"""Category navigation that collapses to a selector in narrow desktop windows."""
from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from koeha.core.i18n import tr
from koeha.ui.widgets import ElidedComboBox


class SettingsSections(QWidget):
    def __init__(self):
        super().__init__()
        self.titles = []
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)
        self.selector = ElidedComboBox()
        self.selector.setAccessibleName(tr("Settings category"))
        self.selector.hide()
        layout.addWidget(self.selector)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(14)

        self.menu_rail = QFrame()
        self.menu_rail.setObjectName("card")
        self.menu_rail.setFixedWidth(188)
        rail_layout = QVBoxLayout(self.menu_rail)
        rail_layout.setContentsMargins(8, 10, 8, 10)
        rail_layout.setSpacing(6)
        rail_header = QLabel(tr("CATEGORIES"))
        rail_header.setObjectName("section")
        rail_header.setContentsMargins(8, 2, 8, 4)
        rail_layout.addWidget(rail_header)

        self.menu = QListWidget()
        self.menu.setObjectName("settingsMenu")
        self.menu.setAccessibleName(tr("Settings category"))
        self.menu.setSpacing(2)
        self.menu.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        rail_layout.addWidget(self.menu, 1)

        row.addWidget(self.menu_rail)
        self.pages = QStackedWidget()
        row.addWidget(self.pages, 1)
        layout.addLayout(row, 1)
        self.menu.currentRowChanged.connect(self.select)
        self.selector.currentIndexChanged.connect(self.select)

    def add_section(self, title, widget, *, footer=None):
        self.titles.append(title)
        area = QScrollArea()
        area.setFrameShape(QFrame.Shape.NoFrame)
        area.setWidgetResizable(True)
        area.setWidget(widget)
        if footer is None:
            self.pages.addWidget(area)
        else:
            panel = QWidget()
            layout = QVBoxLayout(panel)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(8)
            layout.addWidget(area, 1)
            layout.addWidget(footer)
            self.pages.addWidget(panel)
        self.menu.addItem(tr(title))
        self.menu.item(self.menu.count() - 1).setToolTip(tr(title))
        self.selector.addItem(tr(title))
        if self.pages.count() == 1:
            self.select(0)

    def select(self, index):
        if index < 0:
            return
        with QSignalBlocker(self.menu), QSignalBlocker(self.selector):
            self.menu.setCurrentRow(index)
            self.selector.setCurrentIndex(index)
        self.pages.setCurrentIndex(index)

    def select_title(self, title):
        self.select(self.titles.index(title))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        compact = self.width() < 860
        self.menu_rail.setVisible(not compact)
        self.menu.setVisible(not compact)
        self.selector.setVisible(compact)
