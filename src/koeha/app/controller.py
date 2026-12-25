import os
import threading
import uuid
from dataclasses import dataclass, replace

import httpx
from PySide6.QtCore import QObject, Signal

from koeha.audio.applications import application_audio_supported
from koeha.audio.capture import capture, capture_application, file_audio, frames
from koeha.audio.pipeline import LivePipeline
from koeha.audio.vad import VoiceDetector
from koeha.audio.vocal import ensure_kim_vocal_2, kim_vocal_2_path, load_music_separator
from koeha.core.paths import data_root
from koeha.core.settings import MUSIC_VOCAL_VAD, Settings
from koeha.history.store import History
from koeha.models.catalog import (
    BUILTIN_TRANSLATION_MODEL_ID,
    by_id,
    delete_model,
    is_ready,
    is_translation_model,
    prepare,
)
from koeha.models.engines import check_engine, delete_engine, repair_engine
from koeha.recognition.recognizer import (
    CPU_NOTICE,
    Recognizer,
    WorkerVocalSeparator,
    recognition_context,
)
from koeha.translation.connection_profiles import is_builtin_provider
from koeha.translation.local_server import LocalTranslationServer
from koeha.translation.prompt_profiles import subtitle_request_instruction, translation_instruction
from koeha.translation.translator import Translator


@dataclass(frozen=True)
class AudioInput:
    source: str
    device: int | None = None
    device_name: str = ""
    application: object | None = None


class _SourceStop:
    """Stop token for one live audio source that triggers on switch or session stop."""

    def __init__(self, session_stop: threading.Event):
        self._session_stop = session_stop
        self._switched = threading.Event()

    def set(self) -> None:
        self._switched.set()

    def is_set(self) -> bool:
        return self._switched.is_set() or self._session_stop.is_set()


def _capture_chunks(current: AudioInput, stop: _SourceStop):
    """Let frames() drain the old input even when the device reports an error on close."""
    if stop.is_set():
        return
    try:
        if current.source == "application":
            yield from capture_application(current.application, stop)
        else:
            yield from capture(current.source, current.device, stop, current.device_name)
    except (OSError, RuntimeError):
        if not stop.is_set():
            raise


class Controller(QObject):
    caption = Signal(object)
    level = Signal(float)
    status = Signal(str)
    error = Signal(str)
    running = Signal(bool)
    finished = Signal()
    models_changed = Signal()
    preparing = Signal(str, bool)
    progress = Signal(str, object)  # model id, models.Progress or a plain message
    engine_progress = Signal(str, object)
    engine_checked = Signal(str, object)
    engine_busy = Signal(str, bool)

    def __init__(self):
        super().__init__()
        self.root = data_root()
        self.settings, self.settings_warning = self._load_settings(self.root / "settings.json")
        self.history = History(self.root / "history.sqlite3")
        self.pipeline = None
        self.stop_event = threading.Event()
        self.thread = None
        self.jobs = {}
        self.session = None
        self.generation = ""
        self._session_settings = None
        self._translation_prompt = None
        self._translator = None
        self._draft_lock = threading.Lock()
        self._audio_lock = threading.Lock()
        self._audio_changed = threading.Condition(self._audio_lock)
        self._audio_input = None
        self._audio_revision = 0
        self._audio_failed = False
        self._source_stop = None

    @staticmethod
    def _load_settings(path):
        """Start with defaults instead of refusing to launch; keep the unreadable file for inspection."""
        try:
            return Settings.load(path), ""
        except (OSError, ValueError, TypeError, AttributeError) as error:
            backup = path.with_name("settings.invalid.json")
            try:
                os.replace(path, backup)
                kept = f" The previous file was kept as {backup.name}."
            except OSError:
                kept = ""
            return Settings(), f"Settings could not be loaded ({error}); defaults are in use.{kept}"

    def save(self, settings):
        settings.save(self.root / "settings.json")
        self.settings = settings

    def prepare(self, model_id):
        if self.jobs or (self.thread and self.thread.is_alive()):
            self.error.emit("Stop the session and wait for current setup work before changing engines or models.")
            return
        cancel = threading.Event()
        self.jobs[model_id] = cancel
        self.preparing.emit(model_id, True)
        def work():
            try:
                prepare(self.root, by_id(model_id), lambda text: self.progress.emit(model_id, text), cancel.is_set)
            except InterruptedError:
                self.progress.emit(model_id, "Setup cancelled; prepare again to resume")
            except Exception as error:
                self.error.emit(str(error))
                self.progress.emit(model_id, str(error))
            finally:
                self.jobs.pop(model_id, None)
                self.preparing.emit(model_id, False)
                self.models_changed.emit()
        threading.Thread(target=work, name="koeha-model-setup", daemon=True).start()

    def check_runtime(self, engine_id, repair=False):
        if self.jobs or (self.thread and self.thread.is_alive()):
            self.error.emit("Stop the session and wait for current setup work before changing engines or models.")
            return
        cancel = threading.Event()
        job = "engine:" + engine_id
        self.jobs[job] = cancel
        self.engine_busy.emit(engine_id, True)
        def work():
            try:
                operation = repair_engine if repair else check_engine
                result = operation(self.root, engine_id, lambda update: self.engine_progress.emit(engine_id, update),
                                   cancel.is_set)
                self.engine_checked.emit(engine_id, result)
            except InterruptedError:
                self.engine_progress.emit(engine_id, "Runtime operation cancelled")
            except Exception as error:
                self.engine_progress.emit(engine_id, str(error))
                self.error.emit(str(error))
            finally:
                self.jobs.pop(job, None)
                self.engine_busy.emit(engine_id, False)
                self.models_changed.emit()
        threading.Thread(target=work, name="koeha-engine-maintenance", daemon=True).start()

    def delete_model(self, model_id):
        if self.jobs or (self.thread and self.thread.is_alive()):
            self.error.emit("Stop the session and wait for current setup work before changing engines or models.")
            return False
        try:
            delete_model(self.root, by_id(model_id))
        except Exception as error:
            self.error.emit(str(error))
            return False
        self.models_changed.emit()
        return True

    def delete_runtime(self, engine_id):
        if self.jobs or (self.thread and self.thread.is_alive()):
            self.error.emit("Stop the session and wait for current setup work before changing engines or models.")
            return False
        try:
            delete_engine(self.root, engine_id)
        except Exception as error:
            self.error.emit(str(error))
            return False
        self.models_changed.emit()
        return True

    @staticmethod
    def _builtin_translation_model(settings):
        if settings.target == "off":
            return None
        profile = next((p for p in settings.translation_profiles if p.id == settings.translation_profile), None)
        if profile is None or not is_builtin_provider(profile.provider):
            return None
        model_id = (profile.model or settings.translation_model or BUILTIN_TRANSLATION_MODEL_ID).strip()
        try:
            model = by_id(model_id)
        except StopIteration:
            return None
        return model if is_translation_model(model) else None

    @staticmethod
    def _make_audio_input(source, device=None, device_name="", application=None):
        if source not in {"system", "microphone", "application"}:
            raise ValueError("Unknown audio source")
        if source == "application":
            return AudioInput("application", None, "", application)
        return AudioInput(source, device, device_name if device is not None else "", None)

    def start(self, file=None, *, application=None):
        if self.jobs:
            self.error.emit("Wait for setup or engine maintenance to finish before starting a session.")
            return
        if self.thread and self.thread.is_alive():
            return
        settings = replace(self.settings)
        settings.validate()
        if file is None and settings.source == "application":
            if not application_audio_supported():
                self.error.emit("Application audio requires Windows build 20348 or later.")
                return
            if application is None:
                self.error.emit("Choose an application in Live before starting.")
                return
        model = by_id(settings.model)
        if not is_ready(self.root, model):
            self.error.emit("Download the selected recognition model in Models before starting.")
            return
        active_profile = next((p for p in settings.translation_profiles if p.id == settings.translation_profile), None)
        if settings.target != "off" and active_profile is not None and is_builtin_provider(active_profile.provider):
            builtin_model = self._builtin_translation_model(settings)
            if builtin_model is None or not is_ready(self.root, builtin_model):
                self.error.emit("Download the selected built-in translation model in Models before starting.")
                return
        elif settings.target != "off" and not settings.translation_model.strip():
            self.error.emit("Enter a translation model in Settings, or choose No translation.")
            return
        self.generation = uuid.uuid4().hex
        self.session = self.history.create(file.name if file else "Live · " + model.name) if settings.save_history else None
        self.stop_event = threading.Event()
        self._session_settings = settings
        self._translation_prompt = translation_instruction(settings)
        with self._audio_lock:
            self._audio_input = (
                None
                if file is not None
                else self._make_audio_input(settings.source, settings.device, settings.device_name, application)
            )
            # Revision zero is the original input, even if the user switches during model loading.
            self._audio_revision = 0
            self._audio_failed = False
            self._source_stop = None
        self.running.emit(True)
        self.thread = threading.Thread(target=self._run, args=(settings, model, file, self.generation, application),
                                       name="koeha-session", daemon=True)
        self.thread.start()

    def _run(self, settings, model, file, generation, application=None):
        decoder = translator = local_server = None
        local_server_error = None
        local_server_thread = None
        session = self.session
        def emit(caption):
            if generation == self.generation:
                if session and caption.final:
                    self.history.save(session, caption)
                self.caption.emit(caption)
        try:
            builtin_model = self._builtin_translation_model(settings)
            if builtin_model is not None:
                prompt_text = self._translation_prompt or translation_instruction(settings)
                warmup_prompt = prompt_text + "\n\n" + subtitle_request_instruction(settings.target)

                def start_local_translation():
                    nonlocal local_server, local_server_error
                    try:
                        server = LocalTranslationServer(self.root, builtin_model, self.stop_event.is_set)
                        local_server = server
                        server.warmup(warmup_prompt)
                    except BaseException as err:
                        local_server_error = err

                local_server_thread = threading.Thread(
                    target=start_local_translation, name="koeha-translation-server", daemon=True
                )
                local_server_thread.start()

            vocal_model = None
            if settings.vad_profile == MUSIC_VOCAL_VAD and model.runtime != "llama":
                try:
                    if not kim_vocal_2_path(self.root).is_file():
                        self.status.emit("Downloading vocal separator (Kim Vocal 2)")
                    vocal_model = ensure_kim_vocal_2(self.root, cancel=self.stop_event.is_set)
                except InterruptedError:
                    return
                except (httpx.HTTPError, OSError):
                    vocal_model = None

            extra = {"transcript_mode": settings.cohere_transcript_mode} if model.id.startswith("cohere-transcribe-2") else {}
            if vocal_model is not None:
                extra["vocal_model"] = vocal_model
            decoder = Recognizer(self.root, model, settings.language, recognition_context(settings),
                                 self.status.emit, self.stop_event.is_set, **extra)
            if self.stop_event.is_set():
                return
            if local_server_thread is not None:
                if local_server_thread.is_alive():
                    self.status.emit("Loading local translation model")
                local_server_thread.join()
                if self.stop_event.is_set():
                    return
                if local_server_error is not None:
                    if isinstance(local_server_error, InterruptedError):
                        return
                    raise local_server_error
            if decoder.device == "cpu":
                # The session still runs; the banner explains why captions may fall behind.
                self.error.emit(CPU_NOTICE)
            if local_server is not None:
                translator = Translator(settings, emit, self.error.emit, url_override=local_server.url)
            else:
                translator = Translator(settings, emit, self.error.emit)
            with self._draft_lock:
                self._translator = translator
                active = self._session_settings
                if active is not None and active.draft_translation != settings.draft_translation:
                    translator.set_draft_enabled(active.draft_translation)
            def recognized(caption):
                emit(caption)
                translator.submit(caption, system_prompt=self._translation_prompt)
            separator = None
            if settings.vad_profile == MUSIC_VOCAL_VAD:
                if getattr(decoder, "has_worker_vocal", False):
                    separator = WorkerVocalSeparator(decoder)
                elif model.runtime == "llama" or vocal_model is not None:
                    separator = load_music_separator(
                        self.root, self.status.emit, self.stop_event.is_set, verified_path=vocal_model
                    )
                    if self.stop_event.is_set():
                        return
            self.pipeline = LivePipeline(settings, decoder, recognized, self.level.emit, realtime=file is None,
                                         detector=VoiceDetector(self.root / "vad/silero.onnx",
                                                                settings.speech_confidence,
                                                                profile=settings.vad_profile),
                                         separator=separator)
            self.pipeline.stop = self.stop_event
            if file:
                audio = frames(file_audio(file))
                self.status.emit("Transcribing file")
            else:
                with self._audio_lock:
                    if self._audio_input is None:
                        self._audio_input = self._make_audio_input(
                            settings.source, settings.device, settings.device_name, application
                        )
                audio = self._live_audio_frames()
            self.pipeline.run(audio)
        except InterruptedError:
            pass
        except Exception as error:
            self.error.emit(str(error))
        finally:
            self.status.emit("Finishing pending translations")
            if translator:
                translator.close()
            if local_server_thread is not None and local_server_thread.is_alive():
                local_server_thread.join(timeout=15)
            if local_server is not None:
                local_server.close()
            if decoder:
                decoder.close()
            self.pipeline = None
            with self._audio_lock:
                self._audio_input = None
                self._audio_failed = False
                self._source_stop = None
                self._audio_changed.notify_all()
            with self._draft_lock:
                self._translator = None
                self._session_settings = None
            self._translation_prompt = None
            self.level.emit(0)
            self.status.emit("Ready")
            self.running.emit(False)
            self.finished.emit()

    def _live_audio_frames(self):
        while not self.stop_event.is_set():
            with self._audio_lock:
                current = self._audio_input
                revision = self._audio_revision
                switched = revision != 0
                if current is None:
                    return
                source_stop = _SourceStop(self.stop_event)
                self._source_stop = source_stop
                self._audio_failed = False
            stream = _capture_chunks(current, source_stop)
            failed_error = None
            try:
                self.status.emit("Listening")
                # Capture stops taking new input on switch. Drain its resampler and final partial frame.
                for frame in frames(stream):
                    if self.stop_event.is_set():
                        return
                    yield frame
                # Process loopback reaches EOF when an already-open application exits.
                if switched and current.source == "application" and not source_stop.is_set():
                    failed_error = RuntimeError("The selected application closed. Choose an application in Live.")
            except Exception as error:
                if self.stop_event.is_set():
                    return
                failed_error = error
            finally:
                with self._audio_lock:
                    if self._source_stop is source_stop:
                        self._source_stop = None
                stream.close()
            if self.stop_event.is_set():
                return
            with self._audio_lock:
                pending_switch = self._audio_revision != revision
                if failed_error is not None and not pending_switch and switched:
                    self._audio_failed = True
            if pending_switch:
                yield None
                continue
            if failed_error is not None:
                if not switched:
                    raise failed_error
                self.error.emit(str(failed_error))
                yield None
                with self._audio_lock:
                    while not self.stop_event.is_set() and self._audio_revision == revision:
                        self._audio_changed.wait(0.1)
                continue
            return

    def switch_audio_input(self, source, device=None, device_name="", *, application=None):
        target = self._make_audio_input(source, device, device_name, application)
        if target.source == "application":
            if not application_audio_supported():
                self.error.emit("Application audio requires Windows build 20348 or later.")
                return False
            if target.application is None:
                return False
        with self._audio_lock:
            if self._session_settings is None or self._audio_input is None or self.stop_event.is_set():
                return False
            if target == self._audio_input and not self._audio_failed:
                return False
            self._audio_input = target
            self._audio_revision += 1
            self._audio_failed = False
            with self._draft_lock:
                if self._session_settings is not None:
                    self._session_settings = replace(
                        self._session_settings,
                        source=target.source,
                        device=target.device,
                        device_name=target.device_name,
                        application_path=(
                            target.application.executable
                            if target.application is not None
                            else self._session_settings.application_path
                        ),
                    )
            if self._source_stop is not None:
                self._source_stop.set()
            self._audio_changed.notify_all()
        return True

    def select_translation_style(self, profile):
        settings = self._session_settings
        if settings is not None:
            self._translation_prompt = translation_instruction(replace(
                settings, prompt_profile=profile.id, prompt_profiles=[profile]))

    def set_draft_translation(self, enabled):
        with self._draft_lock:
            if self._session_settings is not None:
                self._session_settings = replace(self._session_settings, draft_translation=bool(enabled))
            if self._translator is not None:
                self._translator.set_draft_enabled(enabled)

    def stop(self):
        self.status.emit("Stopping; finishing the last audio window")
        self.stop_event.set()
        with self._audio_lock:
            if self._source_stop is not None:
                self._source_stop.set()
            self._audio_changed.notify_all()

    def cancel(self, model_id):
        if cancel := self.jobs.get(model_id):
            cancel.set()
            if model_id.startswith("engine:"):
                self.engine_progress.emit(model_id.split(":", 1)[1], "Cancelling setup…")
            else:
                self.progress.emit(model_id, "Cancelling setup…")

    def shutdown(self):
        self.stop()
        for cancel in list(self.jobs.values()):
            cancel.set()
