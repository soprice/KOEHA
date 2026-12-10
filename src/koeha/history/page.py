"""The Sessions page: browse, export and delete saved transcripts."""
import html
from pathlib import Path

from PySide6.QtCore import QSize, Qt
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QSplitter,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from koeha.core.i18n import tr
from koeha.history.store import export, local_time
from koeha.ui.components import ElidedLabel, button, card, empty_html, label


def _format_cue_clock(seconds):
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours:02}:{minutes:02}:{secs:02}"
    return f"{minutes:02}:{secs:02}"


def _session_row_widget(title, stamp):
    row = QWidget()
    row.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    box = QVBoxLayout(row)
    box.setContentsMargins(0, 0, 0, 0)
    box.setSpacing(2)
    title_lbl = ElidedLabel()
    title_lbl.setText(title)
    title_lbl.setStyleSheet("font-size: 13px; font-weight: 600; color: #ECEEF2;")
    stamp_lbl = label(stamp, "mono")
    stamp_lbl.setWordWrap(False)
    box.addWidget(title_lbl)
    box.addWidget(stamp_lbl)
    return row


class SessionsPage:
    """MainWindow mixin. The Sessions page: browse, export and delete saved transcripts.

    Relies on the shell for self.controller, self.page, self.navigate, self.show_error and
    self.update_activity; see koeha.ui.main_window."""

    def build_sessions(self):
        page, layout = self.page("Sessions", "Saved transcripts and translations, ordered by audio time.")
        self._all_sessions = []

        self.sessions_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.sessions_splitter.setChildrenCollapsible(False)

        left_card, left_layout = card("card")
        left_layout.setContentsMargins(12, 12, 12, 12)
        left_layout.setSpacing(10)

        left_header = QHBoxLayout()
        left_header.setContentsMargins(0, 0, 0, 0)
        left_header.addWidget(label("SAVED SESSIONS", "section"), 1)
        self.session_count_badge = label("0", "badgeMuted")
        self.session_count_badge.setWordWrap(False)
        left_header.addWidget(self.session_count_badge)
        left_layout.addLayout(left_header)

        self.session_search = QLineEdit()
        self.session_search.setObjectName("searchInput")
        self.session_search.setClearButtonEnabled(True)
        self.session_search.setPlaceholderText(tr("Search sessions…"))
        self.session_search.setAccessibleName(tr("Search sessions"))
        self.session_search.textChanged.connect(lambda _text: self.filter_sessions())
        left_layout.addWidget(self.session_search)

        self.session_list = QListWidget()
        self.session_list.setObjectName("sessionList")
        self.session_list.currentItemChanged.connect(self.select_session)
        left_layout.addWidget(self.session_list, 1)

        right_card, right_layout = card("card")
        right_layout.setContentsMargins(16, 14, 16, 14)
        right_layout.setSpacing(12)

        detail_header = QHBoxLayout()
        detail_header.setContentsMargins(0, 0, 0, 0)
        detail_header.setSpacing(12)

        title_col = QVBoxLayout()
        title_col.setContentsMargins(0, 0, 0, 0)
        title_col.setSpacing(2)
        self.session_title_label = ElidedLabel()
        self.session_title_label.setObjectName("panelTitle")
        self.session_title_label.setText(tr("No session selected"))
        self.session_meta_label = label("", "mono")
        self.session_meta_label.setWordWrap(False)
        title_col.addWidget(self.session_title_label)
        title_col.addWidget(self.session_meta_label)
        detail_header.addLayout(title_col, 1)

        actions = QHBoxLayout()
        actions.setContentsMargins(0, 0, 0, 0)
        actions.setSpacing(8)
        self.session_refresh_button = button("Refresh", self.refresh_sessions, "chipBtn")
        self.session_refresh_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.session_export_button = button("Export", self.export_session, "primary")
        self.session_export_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.session_delete_button = button("Delete", self.delete_session, "stop")
        self.session_delete_button.setCursor(Qt.CursorShape.PointingHandCursor)
        actions.addWidget(self.session_refresh_button)
        actions.addWidget(self.session_export_button)
        actions.addWidget(self.session_delete_button)
        detail_header.addLayout(actions)
        right_layout.addLayout(detail_header)

        divider = QFrame()
        divider.setFrameShape(QFrame.Shape.HLine)
        divider.setFixedHeight(1)
        divider.setStyleSheet("background: #1E222B; border: 0;")
        right_layout.addWidget(divider)

        self.session_text = QTextBrowser()
        self.session_text.setOpenExternalLinks(False)
        right_layout.addWidget(self.session_text, 1)

        self.sessions_splitter.addWidget(left_card)
        self.sessions_splitter.addWidget(right_card)
        self.sessions_splitter.setStretchFactor(0, 4)
        self.sessions_splitter.setStretchFactor(1, 7)
        self.sessions_splitter.setSizes([340, 620])
        layout.addWidget(self.sessions_splitter, 1)

        self.session_export_button.setEnabled(False)
        self.session_delete_button.setEnabled(False)
        return page

    def refresh_sessions(self):
        current = self.session_list.currentItem()
        selected_id = current.data(Qt.ItemDataRole.UserRole) if current else None
        self._all_sessions = self.controller.history.sessions()
        self.filter_sessions(selected_id=selected_id)

    def filter_sessions(self, *, selected_id=None):
        if selected_id is None:
            current = self.session_list.currentItem()
            if current is not None:
                selected_id = current.data(Qt.ItemDataRole.UserRole)
        query = self.session_search.text().strip().casefold() if hasattr(self, "session_search") else ""
        filtered = [
            entry for entry in self._all_sessions
            if not query or query in entry[2].casefold() or query in local_time(entry[1]).casefold()
        ]
        self.session_list.clear()
        target_row = -1
        for idx, (session, created, title) in enumerate(filtered):
            stamp = local_time(created)
            row_widget = _session_row_widget(title, stamp)
            item = QListWidgetItem()
            item.setToolTip(f"{title} — {stamp}")
            item.setData(Qt.ItemDataRole.UserRole, session)
            item.setData(Qt.ItemDataRole.UserRole + 1, (created, title))
            item.setData(Qt.ItemDataRole.AccessibleTextRole, f"{title} — {stamp}")
            item.setSizeHint(QSize(0, max(58, row_widget.sizeHint().height() + 20)))
            self.session_list.addItem(item)
            self.session_list.setItemWidget(item, row_widget)
            if session == selected_id:
                target_row = idx
        if hasattr(self, "session_count_badge"):
            self.session_count_badge.setText(str(len(filtered)))
        if filtered:
            self.session_list.setCurrentRow(target_row if target_row >= 0 else 0)
        else:
            self.select_session(None)

    def _format_session_html(self, captions):
        if not captions:
            return empty_html("No captions in this session", "Finalized captions saved during Live appear here.")
        blocks = []
        for caption in captions:
            clock = html.escape(_format_cue_clock(caption.start))
            orig = html.escape(caption.text).replace("\n", "<br>")
            trans_html = ""
            if caption.translation:
                trans = html.escape(caption.translation).replace("\n", "<br>")
                trans_html = (
                    "<div style='color:#ECEEF2;font-size:15px;font-weight:500;"
                    f"margin-top:4px;line-height:1.45;'>{trans}</div>"
                )
            blocks.append(
                "<div style='padding:10px 4px 12px 4px;border-bottom:1px solid #1E222B;'>"
                f"<div style='color:#768396;font-family:Cascadia Mono,Consolas,monospace;font-size:12px;'>{clock}</div>"
                f"<div style='color:#A9B4C4;font-size:13px;margin-top:3px;line-height:1.45;'>{orig}</div>"
                f"{trans_html}"
                "</div>"
            )
        return "".join(blocks)

    def select_session(self, item, previous=None):
        has_buttons = hasattr(self, "session_export_button") and hasattr(self, "session_delete_button")
        if item:
            session_id = item.data(Qt.ItemDataRole.UserRole)
            meta = item.data(Qt.ItemDataRole.UserRole + 1)
            captions = self.controller.history.captions(session_id)
            if meta is not None:
                created, title = meta
                stamp = local_time(created)
            else:
                lines = item.text().splitlines()
                title = lines[0] if lines else item.text()
                stamp = lines[1] if len(lines) > 1 else ""
            if hasattr(self, "session_title_label"):
                self.session_title_label.setText(title)
            if hasattr(self, "session_meta_label"):
                parts = [p for p in (stamp, f"{len(captions)} lines") if p]
                self.session_meta_label.setText("  ·  ".join(parts))
            if has_buttons:
                self.session_export_button.setEnabled(True)
                self.session_delete_button.setEnabled(True)
            self.session_text.setHtml(self._format_session_html(captions))
        else:
            if hasattr(self, "session_title_label"):
                self.session_title_label.setText(tr("No session selected"))
            if hasattr(self, "session_meta_label"):
                self.session_meta_label.setText("")
            if has_buttons:
                self.session_export_button.setEnabled(False)
                self.session_delete_button.setEnabled(False)
            self.session_text.clear()

    def export_dialog(self, captions):
        path, _ = QFileDialog.getSaveFileName(self, "Export subtitles", "captions.srt",
            "SubRip (*.srt);;WebVTT (*.vtt);;Plain text (*.txt);;JSON (*.json)")
        if path:
            try:
                export(captions, Path(path))
                self.statusBar().showMessage("Exported " + path, 5000)
            except Exception as error:
                self.show_error(str(error))

    def export_session(self):
        if item := self.session_list.currentItem():
            self.export_dialog(self.controller.history.captions(item.data(Qt.ItemDataRole.UserRole)))

    def delete_session(self):
        if self.active:
            self.show_error("Stop the active session before deleting saved sessions.")
            return
        if item := self.session_list.currentItem():
            if QMessageBox.question(self, "Delete session", "Delete this saved transcript?") == QMessageBox.StandardButton.Yes:
                self.controller.history.delete(item.data(Qt.ItemDataRole.UserRole))
                self.refresh_sessions()
