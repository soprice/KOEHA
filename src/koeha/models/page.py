"""The Models page: download, verify and repair models, with setup progress."""

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QMessageBox,
    QProgressBar,
    QVBoxLayout,
)

from koeha.core.i18n import tr
from koeha.models.catalog import (
    ALL_MODELS,
    MODELS,
    TRANSLATION_MODELS,
    Progress,
    _size,
    by_id,
    has_model_files,
    is_ready,
    is_translation_model,
    known_runtime_damage,
    llama_cuda_variant,
    model_disk_bytes,
)
from koeha.ui.components import ElidedLabel, button, label
from koeha.ui.motion import fade_in, set_progress


def _set_object_name(widget, name):
    if widget.objectName() == name:
        return
    widget.setObjectName(name)
    widget.style().unpolish(widget)
    widget.style().polish(widget)
    widget.update()


class ModelsPage:
    """MainWindow mixin. The Models page: download, verify and repair models, with setup progress.

    Relies on the shell for self.controller, self.page, self.navigate, self.show_error and
    self.update_activity; see koeha.ui.main_window."""

    def build_models(self):
        page, layout = self.page("Models", "Download a model to use it. Downloads only start when you choose them.")
        self.model_delete_buttons = getattr(self, "model_delete_buttons", {})

        self.models_summary_strip = QFrame()
        self.models_summary_strip.setObjectName("summaryStrip")
        strip_layout = QHBoxLayout(self.models_summary_strip)
        strip_layout.setContentsMargins(16, 12, 16, 12)
        strip_layout.setSpacing(16)

        strip_info = QVBoxLayout()
        strip_info.setContentsMargins(0, 0, 0, 0)
        strip_info.setSpacing(2)
        strip_info.addWidget(label("Model Library & Local Runtimes", "panelTitle"))
        strip_info.addWidget(label("All models run on this computer and verify SHA-256 checksums.", "muted"))
        strip_layout.addLayout(strip_info, 1)

        metrics = QHBoxLayout()
        metrics.setContentsMargins(0, 0, 0, 0)
        metrics.setSpacing(16)

        disk_box = QVBoxLayout()
        disk_box.setContentsMargins(0, 0, 0, 0)
        disk_box.setSpacing(1)
        disk_box.addWidget(label("DISK USED", "section"))
        self.models_disk_label = label("0 MB", "mono")
        self.models_disk_label.setWordWrap(False)
        disk_box.addWidget(self.models_disk_label)
        metrics.addLayout(disk_box)

        count_box = QVBoxLayout()
        count_box.setContentsMargins(0, 0, 0, 0)
        count_box.setSpacing(1)
        count_box.addWidget(label("INSTALLED", "section"))
        self.models_count_label = label(f"0 / {len(ALL_MODELS)}", "mono")
        self.models_count_label.setWordWrap(False)
        count_box.addWidget(self.models_count_label)
        metrics.addLayout(count_box)

        self.models_local_badge = label("Local inference", "badgeReady")
        self.models_local_badge.setWordWrap(False)
        metrics.addWidget(self.models_local_badge, 0, Qt.AlignmentFlag.AlignVCenter)

        strip_layout.addLayout(metrics)
        layout.addWidget(self.models_summary_strip)

        sections = (
            ("Speech recognition", MODELS),
            ("Built-in local translation", TRANSLATION_MODELS),
        )
        for heading, group in sections:
            sec_row = QHBoxLayout()
            sec_row.setContentsMargins(0, 4, 0, 0)
            sec_row.addWidget(label(heading, "section"), 1)
            sec_count = label(f"{len(group)} models", "mono")
            sec_count.setWordWrap(False)
            sec_row.addWidget(sec_count)
            layout.addLayout(sec_row)

            for model in group:
                panel = QFrame()
                panel.setObjectName("modelRow")
                panel.setMinimumWidth(0)
                content = QVBoxLayout(panel)
                content.setContentsMargins(14, 12, 14, 12)
                content.setSpacing(8)

                row = QHBoxLayout()
                row.setContentsMargins(0, 0, 0, 0)
                row.setSpacing(12)

                info = QVBoxLayout()
                info.setContentsMargins(0, 0, 0, 0)
                info.setSpacing(4)

                title_row = QHBoxLayout()
                title_row.setContentsMargins(0, 0, 0, 0)
                title_row.setSpacing(8)
                title_lbl = ElidedLabel()
                title_lbl.setObjectName("panelTitle")
                title_lbl.setText(tr(model.name))
                state = label("Not installed", "badgeMuted")
                state.setWordWrap(False)
                title_row.addWidget(title_lbl, 1)
                title_row.addWidget(state, 0, Qt.AlignmentFlag.AlignVCenter)
                info.addLayout(title_row)

                meta = label(f"{model.size}  ·  {model.license}  ·  {model.repo}", "mono")
                meta.setWordWrap(True)
                info.addWidget(meta)
                row.addLayout(info, 1)

                btn_row = QHBoxLayout()
                btn_row.setContentsMargins(0, 0, 0, 0)
                btn_row.setSpacing(8)
                delete_btn = button("Delete", lambda checked=False, mid=model.id: self.delete_model_action(mid), "stop")
                delete_btn.setCursor(Qt.CursorShape.PointingHandCursor)
                delete_btn.setToolTip(tr("Delete the downloaded model files from this computer"))
                delete_btn.hide()
                btn_row.addWidget(delete_btn)
                action = button("Download", lambda checked=False, mid=model.id: self.model_action(mid), "primary")
                action.setCursor(Qt.CursorShape.PointingHandCursor)
                action.setToolTip(tr("Download the model and its required runtime only when clicked"))
                btn_row.addWidget(action)
                row.addLayout(btn_row, 0)

                content.addLayout(row)

                bar = QProgressBar()
                bar.setTextVisible(False)
                bar.setAccessibleName(tr("Setup progress") + " · " + model.name)
                bar.hide()
                content.addWidget(bar)

                self.model_controls[model.id] = (action, state, bar)
                self.model_panels[model.id] = panel
                self.model_delete_buttons[model.id] = delete_btn
                layout.addWidget(panel)
        layout.addStretch()
        return page

    def show_model_download(self, model_id=None):
        """Jump straight to the Models page and scroll the target model card into view."""
        self.navigate(1)
        panel = getattr(self, "model_panels", {}).get(model_id)
        if panel is None:
            return
        scroll_area = self.page_scrolls[1] if len(getattr(self, "page_scrolls", ())) > 1 else None
        action = self.model_controls[model_id][0]

        def focus_card():
            if scroll_area is not None:
                scroll_area.ensureWidgetVisible(panel, 0, 28)
            action.setFocus()
            fade_in(panel, start=0.55)

        QTimer.singleShot(0, focus_card)

    def _required_runtimes(self, model):
        if is_translation_model(model):
            return ("llama-cuda",) if llama_cuda_variant() is not None else ("llama",)
        return (model.runtime, "vad")

    def model_action(self, model_id):
        if model_id in self.controller.jobs:
            self.controller.cancel(model_id)
        else:
            model = by_id(model_id)
            broken = next((runtime for runtime in self._required_runtimes(model)
                           if known_runtime_damage(self.controller.root, runtime)), None)
            if broken:
                self.navigate(4)
                self.settings_sections.select_title("Engines & Frameworks")
                self.controller.check_runtime(broken, repair=True)
                return
            self.controller.prepare(model_id)

    def delete_model_action(self, model_id):
        if self.active or self.controller.jobs:
            self.show_error("Stop the session and wait for current setup work before changing engines or models.")
            return
        model = by_id(model_id)
        size_bytes = model_disk_bytes(self.controller.root, model)
        size_note = f" ({_size(size_bytes)})" if size_bytes > 0 else ""
        prompt = tr("Delete downloaded files for {model}{size}?").format(model=model.name, size=size_note)
        if QMessageBox.question(self, tr("Delete model"), prompt) == QMessageBox.StandardButton.Yes:
            _, state, _ = self.model_controls[model_id]
            state.setProperty("setup_message", None)
            if self.controller.delete_model(model_id):
                self.refresh_models()

    def _safe_model_disk_bytes(self, model):
        try:
            return max(0, int(model_disk_bytes(self.controller.root, model) or 0))
        except OSError:
            return 0

    def _update_models_summary(self):
        total_bytes = sum(self._safe_model_disk_bytes(model) for model in ALL_MODELS)
        installed_count = sum(1 for model in ALL_MODELS if is_ready(self.controller.root, model))
        if hasattr(self, "models_disk_label"):
            self.models_disk_label.setText(_size(total_bytes))
        if hasattr(self, "models_count_label"):
            self.models_count_label.setText(f"{installed_count} / {len(ALL_MODELS)}")

    def refresh_models(self):
        delete_buttons = getattr(self, "model_delete_buttons", {})
        for model in ALL_MODELS:
            action, state, _ = self.model_controls[model.id]
            delete_btn = delete_buttons.get(model.id)
            if model.id in self.controller.jobs:
                if delete_btn is not None:
                    delete_btn.hide()
                _set_object_name(state, "badgeAccent")
                continue
            ready = is_ready(self.controller.root, model)
            has_files = ready or has_model_files(self.controller.root, model)
            broken = any(known_runtime_damage(self.controller.root, runtime)
                         for runtime in self._required_runtimes(model))
            action.setText(tr("Repair runtime" if broken else "Verify / repair" if ready else "Download"))
            _set_object_name(action, "" if (ready and not broken) else "primary")
            if delete_btn is not None:
                delete_btn.setVisible(has_files)
                delete_btn.setEnabled(not self.active and not bool(self.controller.jobs))
            # A cancelled or failed setup keeps its last message until the next attempt.
            if state.property("setup_message") is None:
                state.setWordWrap(False)
                state.setText(tr("Runtime needs repair" if broken else "Ready · local inference" if ready else "Not installed"))
                _set_object_name(state, "badgeWarn" if broken else "badgeReady" if ready else "badgeMuted")
            else:
                state.setWordWrap(True)
                _set_object_name(state, "badgeWarn")
        self._update_models_summary()
        self._refresh_live_model_choices()
        if hasattr(self, "connections"):
            self.connections.refresh_builtin_status()

    def _refresh_live_model_choices(self):
        combo = getattr(self, "model", None)
        if combo is None:
            return
        ready = [model for model in MODELS if is_ready(self.controller.root, model)]
        visible = ready or list(MODELS)
        current = combo.currentData() or self.controller.settings.model
        existing = [combo.itemData(i) for i in range(combo.count())]
        target_ids = [model.id for model in visible]
        if existing == target_ids:
            return
        combo.blockSignals(True)
        try:
            combo.clear()
            for model in visible:
                combo.addItem(model.name, model.id)
            index = combo.findData(current)
            combo.setCurrentIndex(index if index >= 0 else 0)
        finally:
            combo.blockSignals(False)
        if hasattr(self, "update_summary"):
            self.update_summary()

    def on_preparing(self, model_id, active):
        action, state, bar = self.model_controls[model_id]
        delete_btn = getattr(self, "model_delete_buttons", {}).get(model_id)
        _set_object_name(action, "" if active else "primary")
        if active:
            action.setText(tr("Cancel setup"))
            if delete_btn is not None:
                delete_btn.hide()
            state.setProperty("setup_message", None)
            state.setWordWrap(True)
            _set_object_name(state, "badgeAccent")
            set_progress(bar, None)
            bar.show()
            fade_in(bar)
            self.activity_jobs.add(model_id)
        else:
            bar.hide()
            if state.property("setup_message") is not None:
                state.setWordWrap(True)
                _set_object_name(state, "badgeWarn")
            else:
                state.setWordWrap(False)
            self.activity_jobs.discard(model_id)
        self.update_activity()

    def on_engine_activity(self, engine_id, active):
        job = "engine:" + engine_id
        if active:
            self.activity_jobs.add(job)
        else:
            self.activity_jobs.discard(job)
        self.update_activity()

    def on_progress(self, model_id, update):
        _, state, bar = self.model_controls[model_id]
        state.setWordWrap(True)
        if isinstance(update, Progress):
            parts = [f"{update.step}/{update.steps}" if update.steps else "", tr(update.phase),
                     tr(update.task), tr(update.detail)]
            state.setText("  ·  ".join(part for part in parts if part))
            state.setProperty("setup_message", None)
            _set_object_name(state, "badgeAccent")
            set_progress(bar, update.fraction)
        else:
            # Plain messages are cancellations or errors; keep them visible after setup ends.
            state.setText(tr(str(update)))
            state.setProperty("setup_message", str(update))
            _set_object_name(state, "badgeWarn")
