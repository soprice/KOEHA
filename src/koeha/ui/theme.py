"""Obsidian Linear dark theme built from shared design tokens."""
from pathlib import Path

from PySide6.QtCore import QEvent, QLocale, QObject, Qt
from PySide6.QtWidgets import QWidget

TOKENS = {
    "bg": "#0A0B0E",
    "rail": "#0C0D11",
    "topbar": "#0D0E12",
    "surface": "#111318",
    "raised": "#14171F",
    "field": "#0A0B0E",
    "border": "#1E222B",
    "border_strong": "#2B313E",
    "hover": "#191D26",
    "selected": "#1D232E",
    "text": "#ECEEF2",
    "text_2": "#A9B4C4",
    "muted": "#768396",
    "accent": "#34D399",
    "accent_hover": "#4ADEA8",
    "accent_pressed": "#22C58B",
    "on_accent": "#071F18",
    "accent_soft": "#122921",
    "accent_line": "#246652",
    "info": "#38BDF8",
    "info_soft": "#102433",
    "warning": "#FBBF24",
    "warning_soft": "#2A2112",
    "danger_bg": "#2A151B",
    "danger_line": "#5C2633",
    "danger_text": "#FECDD3",
}

STYLE = """
QWidget { background:transparent; color:{text}; font-family:'Segoe UI Variable Text','Segoe UI'; font-size:14px; }
QMainWindow, QWidget#workspace { background:{bg}; }
QLabel { background:transparent; }
QLabel#muted { color:{muted}; }
QLabel#warning { color:{warning}; }
QLabel#caption { color:{muted}; font-size:12px; }
QLabel#heading { font-family:'Segoe UI Variable Display','Segoe UI'; font-size:22px; font-weight:600; letter-spacing:-0.3px; color:{text}; }
QLabel#section { color:{muted}; font-size:11px; font-weight:600; letter-spacing:0.9px; }
QLabel#panelTitle { color:{text}; font-size:14px; font-weight:600; }
QLabel#versionBadge { color:{text_2}; background:{raised}; border:1px solid {border}; border-radius:6px; padding:2px 7px; font-size:12px; }
QLabel#mono { font-family:'Cascadia Mono','Consolas'; font-size:12px; color:{text_2}; }
QLabel#badgeReady { background:{accent_soft}; color:{accent}; border:1px solid {accent_line}; border-radius:9px; padding:2px 8px; font-size:11px; font-weight:600; }
QLabel#badgeMuted { background:{raised}; color:{text_2}; border:1px solid {border}; border-radius:9px; padding:2px 8px; font-size:11px; font-weight:500; }
QLabel#badgeAccent { background:{info_soft}; color:{info}; border:1px solid #1E4460; border-radius:9px; padding:2px 8px; font-size:11px; font-weight:600; }
QLabel#badgeWarn { background:{warning_soft}; color:{warning}; border:1px solid #5C4619; border-radius:9px; padding:2px 8px; font-size:11px; font-weight:600; }
QLabel#state { font-size:12px; font-weight:700; letter-spacing:0.8px; }
QLabel#timer { color:{muted}; font-family:'Cascadia Mono','Consolas'; font-size:12px; }

QFrame#sidebar { background:{rail}; border-right:1px solid {border}; }
QFrame#topbar { background:{topbar}; border-bottom:1px solid {border}; }
QFrame#ribbon { background:{topbar}; border:1px solid {border}; border-radius:12px; }
QFrame#drawer { background:{surface}; border:1px solid {border}; border-radius:12px; }
QFrame#popover { background:{raised}; border:1px solid {border_strong}; border-radius:12px; }
QFrame#card { background:{surface}; border:1px solid {border}; border-radius:12px; }
QFrame#inputCard { background:{raised}; border:1px solid {border}; border-radius:10px; }
QFrame#modelRow { background:{surface}; border:1px solid {border}; border-radius:10px; }
QFrame#modelRow:hover { border-color:{border_strong}; }
QFrame#summaryStrip { background:{surface}; border:1px solid {border}; border-radius:12px; }
QFrame#pill { background:{field}; border:1px solid {border}; border-radius:14px; }
QFrame#banner { background:{danger_bg}; border-bottom:1px solid {danger_line}; }
QFrame#banner QLabel { color:{danger_text}; }

QPushButton { background:{raised}; color:{text}; border:1px solid {border_strong}; border-radius:8px; padding:7px 13px; min-height:16px; }
QPushButton:hover { background:{hover}; border-color:{muted}; }
QPushButton:pressed { background:{selected}; }
QPushButton:disabled { color:#5A6473; background:{surface}; border-color:{border}; }
QPushButton:focus, QComboBox:focus, QLineEdit:focus, QPlainTextEdit:focus, QDoubleSpinBox:focus { border:1px solid {accent}; }
QPushButton:checked { background:{accent_soft}; border-color:{accent_line}; color:{text}; }

QPushButton#primary { background:{accent}; color:{on_accent}; font-weight:600; border:1px solid {accent_hover}; border-radius:8px; }
QPushButton#primary:hover { background:{accent_hover}; border-color:{accent_hover}; }
QPushButton#primary:pressed { background:{accent_pressed}; }
QPushButton#primary:disabled { background:#1F3A30; color:#4D6B5E; border-color:#26473B; }
QPushButton#stop { background:{danger_bg}; color:{danger_text}; font-weight:600; border:1px solid {danger_line}; border-radius:8px; }
QPushButton#stop:hover { background:#381B23; border-color:#7A3244; }
QPushButton#stop:pressed { background:#221015; }

QPushButton#ghost { background:transparent; border:1px solid transparent; color:{text_2}; padding:6px 10px; border-radius:8px; }
QPushButton#ghost:hover { background:{hover}; color:{text}; }
QPushButton#ghost:pressed { background:{selected}; }
QPushButton#ghost:checked { background:{selected}; color:{text}; border-color:{border}; }
QPushButton#link { background:transparent; border:0; color:{info}; padding:4px 6px; }
QPushButton#link:hover { color:#7DD3FC; text-decoration:underline; }
QPushButton#bannerClose { background:transparent; border:0; color:{danger_text}; padding:0; border-radius:6px; }
QPushButton#bannerClose:hover { background:#3D1E26; }

QFrame#sidebar QPushButton#ghost { padding:0; }
QPushButton#nav {
    background:transparent;
    border:0;
    border-left:3px solid transparent;
    border-radius:8px;
    color:{text_2};
    text-align:left;
    padding:0 9px;
    min-height:36px;
    max-height:36px;
    font-size:13px;
    font-weight:500;
}
QPushButton#nav:hover { background:{hover}; color:{text}; }
QPushButton#nav:pressed { background:{surface}; }
QPushButton#nav:checked {
    background:{selected};
    color:{text};
    border-left:3px solid {accent};
    font-weight:600;
}

QPushButton#segment { background:{surface}; color:{text_2}; border:1px solid {border_strong}; border-radius:0; padding:6px 13px; font-size:13px; }
QPushButton#segment[position="first"] { border-top-left-radius:8px; border-bottom-left-radius:8px; }
QPushButton#segment[position="middle"] { border-left:0; }
QPushButton#segment[position="last"] { border-left:0; border-top-right-radius:8px; border-bottom-right-radius:8px; }
QPushButton#segment:hover { background:{hover}; color:{text}; }
QPushButton#segment:checked { background:{accent_soft}; color:{accent}; border-color:{accent_line}; font-weight:600; }

QPushButton#chipBtn {
    background:{surface};
    color:{text_2};
    border:1px solid {border};
    border-radius:8px;
    padding:4px 10px;
    font-size:12px;
    min-height:20px;
}
QPushButton#chipBtn:hover { background:{hover}; color:{text}; border-color:{border_strong}; }
QPushButton#chipBtn:pressed { background:{selected}; }
QPushButton#chipBtn:checked { background:{accent_soft}; color:{accent}; border-color:{accent_line}; }

QPushButton#accentPill {
    background:{accent_soft};
    color:{accent};
    border:1px solid {accent_line};
    border-radius:8px;
    padding:4px 10px;
    font-size:12px;
    font-weight:600;
    min-height:20px;
}
QPushButton#accentPill:hover { background:#18362C; border-color:{accent}; }
QPushButton#accentPill:pressed { background:#0F221B; }

QPushButton#cmdBtn {
    background:{surface};
    color:{text_2};
    border:1px solid {border_strong};
    border-radius:7px;
    padding:3px 10px;
    font-family:'Cascadia Mono','Consolas','Segoe UI';
    font-size:12px;
    min-height:20px;
}
QPushButton#cmdBtn:hover { background:{hover}; color:{text}; border-color:{muted}; }
QPushButton#cmdBtn:pressed { background:{selected}; }

QPushButton#pinBtn {
    background:{surface};
    color:{muted};
    border:1px solid {border};
    border-radius:8px;
    padding:4px 9px;
    min-height:20px;
}
QPushButton#pinBtn:hover { background:{hover}; color:{warning}; border-color:{border_strong}; }
QPushButton#pinBtn:checked { background:{warning_soft}; color:{warning}; border-color:#5C4619; }

QPushButton#varChip {
    background:{raised};
    color:{info};
    border:1px solid {border_strong};
    border-radius:6px;
    padding:2px 8px;
    font-family:'Cascadia Mono','Consolas';
    font-size:12px;
    min-height:18px;
}
QPushButton#varChip:hover { background:{info_soft}; border-color:{info}; color:{text}; }

QComboBox, QLineEdit, QDoubleSpinBox { background:{field}; color:{text}; border:1px solid {border_strong}; border-radius:8px; padding:6px 10px; min-height:18px; }
QComboBox:hover, QLineEdit:hover, QDoubleSpinBox:hover { border-color:{muted}; }
QComboBox:disabled, QLineEdit:disabled, QDoubleSpinBox:disabled { color:#5A6473; background:{surface}; border-color:{border}; }
QLineEdit#searchInput { background:{field}; color:{text}; border:1px solid {border_strong}; border-radius:8px; padding:6px 10px; font-size:13px; min-height:18px; }
QLineEdit#searchInput:hover { border-color:{muted}; }
QLineEdit#searchInput:focus { border:1px solid {accent}; }

/* Qt reserves the drop-down width separately from the content padding. */
QComboBox { padding-right:6px; combobox-popup:0; }
QComboBox:on { border-color:{accent_line}; }
QComboBox::drop-down { subcontrol-origin:padding; subcontrol-position:center right; width:28px; border:0; background:transparent; }
QComboBox::down-arrow { image:url("{assets}/chevron-down.svg"); width:12px; height:12px; }
QComboBox::down-arrow:on { image:url("{assets}/chevron-up.svg"); }
QComboBoxPrivateContainer { background:transparent; border:0; }
QComboBox QAbstractItemView { background:{raised}; color:{text}; border:1px solid {border_strong}; border-radius:10px; padding:4px; outline:0; }
QComboBox QAbstractItemView::item { min-height:30px; padding:0 10px; border-radius:6px; }
QComboBox QAbstractItemView::item:hover { background:{hover}; }
QComboBox QAbstractItemView::item:selected { background:{accent_soft}; color:{accent}; }

QDoubleSpinBox { padding:4px 30px 4px 2px; }
QDoubleSpinBox#translationSampling { padding-bottom:5px; }
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button { subcontrol-origin:border; width:24px; border:0; background:transparent; border-radius:6px; margin:2px 3px; }
QDoubleSpinBox::up-button { subcontrol-position:top right; }
QDoubleSpinBox::down-button { subcontrol-position:bottom right; }
QDoubleSpinBox::up-button:hover, QDoubleSpinBox::down-button:hover { background:{hover}; }
QDoubleSpinBox::up-arrow { image:url("{assets}/chevron-up.svg"); width:10px; height:10px; }
QDoubleSpinBox::down-arrow { image:url("{assets}/chevron-down.svg"); width:10px; height:10px; }

QPlainTextEdit, QTableWidget, QListWidget { background:{field}; color:{text}; border:1px solid {border}; border-radius:8px; padding:10px; }
QPlainTextEdit:hover { border-color:{border_strong}; }
QTextBrowser { background:transparent; border:0; padding:2px; }
QHeaderView::section { background:{raised}; color:{text_2}; border:0; padding:9px; }
QListWidget::item { padding:10px; border-bottom:1px solid {border}; border-radius:6px; }
QListWidget::item:hover { background:{hover}; }
QListWidget::item:selected { background:{selected}; color:{text}; }

QListWidget#promptList, QListWidget#sessionList { background:transparent; border:0; padding:2px; outline:0; }
QListWidget#promptList::item, QListWidget#sessionList::item { padding:8px 10px; border:1px solid transparent; border-radius:8px; margin-bottom:2px; color:{text_2}; border-bottom:0; }
QListWidget#promptList::item:hover, QListWidget#sessionList::item:hover { background:{hover}; color:{text}; }
QListWidget#promptList::item:selected, QListWidget#sessionList::item:selected { background:{selected}; border:1px solid {accent_line}; color:{text}; }

QListWidget#settingsMenu { background:transparent; border:0; padding:2px; font-size:13px; outline:0; }
QListWidget#settingsMenu::item { padding:9px 10px; border:1px solid transparent; border-radius:8px; margin-bottom:2px; color:{text_2}; border-bottom:0; }
QListWidget#settingsMenu::item:hover { background:{hover}; color:{text}; }
QListWidget#settingsMenu::item:selected { background:{selected}; border:1px solid {border_strong}; color:{text}; font-weight:600; }

QSplitter::handle { background:transparent; }
QScrollArea { border:0; background:transparent; }
QScrollBar:vertical { background:transparent; width:7px; margin:2px; }
QScrollBar::handle:vertical { background:#272D38; border-radius:3px; min-height:28px; }
QScrollBar::handle:vertical:hover { background:#3A4352; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height:0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background:transparent; }
QScrollBar:horizontal { background:transparent; height:7px; margin:2px; }
QScrollBar::handle:horizontal { background:#272D38; border-radius:3px; min-width:28px; }
QScrollBar::handle:horizontal:hover { background:#3A4352; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width:0; }
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal { background:transparent; }

QProgressBar { background:{raised}; border:0; border-radius:3px; min-height:4px; max-height:5px; color:transparent; }
QProgressBar::chunk { background:{accent}; border-radius:2px; }
QProgressBar#activity { background:{bg}; border-radius:0; min-height:3px; max-height:3px; }
QProgressBar#activity::chunk { background:{info}; border-radius:0; }
QProgressBar#meter { background:{field}; border:1px solid {border}; border-radius:4px; min-height:7px; max-height:7px; }
QProgressBar#meter::chunk { background:{accent}; border-radius:3px; }

QSlider::groove:horizontal { height:4px; background:{border_strong}; border-radius:2px; }
QSlider::sub-page:horizontal { background:{info}; border-radius:2px; }
QSlider::handle:horizontal { background:{text}; width:14px; margin:-5px 0; border-radius:7px; }
QSlider:focus { border:1px solid {accent}; }
QToolTip { background:{raised}; color:{text}; border:1px solid {border_strong}; padding:6px 8px; border-radius:8px; font-size:12px; }
QCheckBox { spacing:8px; background:transparent; }
QCheckBox::indicator { width:17px; height:17px; border:1px solid {border_strong}; border-radius:5px; background:{field}; }
QCheckBox::indicator:hover { border-color:{accent}; }
QCheckBox::indicator:checked { background:{accent}; border-color:{accent}; }
QCheckBox::indicator:disabled { background:{surface}; border-color:{border}; }
QStatusBar { background:{rail}; border-top:1px solid {border}; color:{muted}; font-size:12px; }
QStatusBar::item { border:0; }
"""
ASSETS = (Path(__file__).parent / "assets").as_posix()
for _name, _value in {**TOKENS, "assets": ASSETS}.items():
    STYLE = STYLE.replace("{" + _name + "}", _value)
STYLE += "QCheckBox::indicator:checked { image: url(\"" + ASSETS + "/check.svg\"); }"


class RoundedPopups(QObject):
    """Give drop-down lists and tooltips real rounded corners.

    Qt shows them as separate square windows, so stylesheet radii alone leave dark corners. Making
    the window frameless and translucent before it is first shown lets the rounded frame show through.
    """

    KINDS = ("QComboBoxPrivateContainer", "QTipLabel")

    def eventFilter(self, obj, event):
        if (event.type() == QEvent.Type.Polish and isinstance(obj, QWidget) and obj.isWindow()
                and obj.metaObject().className() in self.KINDS and not obj.property("koeha_rounded")):
            obj.setProperty("koeha_rounded", True)
            obj.setWindowFlags(obj.windowFlags() | Qt.WindowType.FramelessWindowHint
                               | Qt.WindowType.NoDropShadowWindowHint)
            obj.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        return False


def apply(app):
    # A Thai Windows region format makes Qt show Thai digits (๔.๐๐) in number fields. KOEHA translates its
    # own text, so the Qt locale only formats numbers: keep them in Arabic digits with a "." decimal.
    QLocale.setDefault(QLocale.c())
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    if not hasattr(app, "_koeha_popups"):
        app._koeha_popups = RoundedPopups(app)
        app.installEventFilter(app._koeha_popups)
