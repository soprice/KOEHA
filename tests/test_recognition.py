import json
import queue
import threading

import httpx
import pytest

from koeha.app.controller import Controller
from koeha.core.i18n import THAI
from koeha.core.settings import Settings
from koeha.models.catalog import by_id
from koeha.recognition import worker
from koeha.recognition.recognizer import CPU_NOTICE, LLAMA_MAX_TOKENS, Recognizer


class FakeWorker:
    """Stands in for the inference process: one scripted JSON answer per request line."""
    def __init__(self, ready, answers):
        self.lines = queue.Queue()
        self.lines.put(json.dumps(ready) + "\n")
        self.answers = iter(answers)
        self.requests = []
        self.stdin = self
        self.stdout = iter(self.lines.get, None)

    def write(self, line):
        self.requests.append(json.loads(line))
        self.lines.put(json.dumps(next(self.answers)) + "\n")

    def flush(self):
        pass

    def poll(self):
        return 0


def recognizer(tmp_path, monkeypatch, ready, answers):
    worker = FakeWorker(ready, answers)
    monkeypatch.setattr("koeha.recognition.recognizer.is_ready", lambda *_: True)
    monkeypatch.setattr("koeha.recognition.recognizer.external_popen", lambda *_, **__: worker)
    return Recognizer(tmp_path, by_id("whisper-large-v3"), "ja"), worker


def log_lines(tmp_path, tag):
    text = (tmp_path / "recognition.log").read_text(encoding="utf-8")
    return [line for line in text.splitlines() if line.startswith(f"[{tag}]")]


def test_worker_device_is_kept_and_logged(tmp_path, monkeypatch):
    decoder, worker = recognizer(tmp_path, monkeypatch, {"ready": True, "device": "cpu"}, [])
    try:
        assert decoder.device == "cpu"
    finally:
        decoder.close()
        worker.lines.put(None)
    assert log_lines(tmp_path, "ready") == ["[ready] device=cpu"]


def test_each_decode_logs_latency_and_token_usage(tmp_path, monkeypatch):
    answers = [{"text": "こんにちは", "seconds": 0.25, "tokens": 12, "limit": 440},
               {"text": "ラララララララ", "seconds": 0.5, "tokens": 40, "limit": 440}]
    decoder, worker = recognizer(tmp_path, monkeypatch, {"ready": True, "device": "cuda"}, answers)
    try:
        assert decoder.decode(bytes(64000)) == "こんにちは"
        assert decoder.decode(bytes(32000)) == "ラララ"
    finally:
        decoder.close()
        worker.lines.put(None)
    first, second = log_lines(tmp_path, "decode")
    assert first.startswith("[decode] audio=2.00s latency=")
    assert first.endswith("engine=0.250s tokens=12 limit=440 tokens_per_audio_second=6.0 chars=5")
    assert second.endswith("engine=0.500s tokens=40 limit=440 tokens_per_audio_second=40.0 chars=3")
    summary, = log_lines(tmp_path, "summary")
    assert summary.startswith("[summary] decodes=2 latency_mean=")
    assert summary.endswith("tokens_max=40 tokens_per_audio_second_max=40.0")
    assert "こんにちは" not in (tmp_path / "recognition.log").read_text(encoding="utf-8")


def test_answers_without_usage_fields_still_decode(tmp_path, monkeypatch):
    decoder, worker = recognizer(tmp_path, monkeypatch, {"ready": True}, [{"text": " hello "}])
    try:
        assert decoder.device == ""
        assert decoder.decode(bytes(32000)) == "hello"
    finally:
        decoder.close()
        worker.lines.put(None)
    line, = log_lines(tmp_path, "decode")
    assert "tokens" not in line and "engine" not in line and line.endswith("chars=5")


def test_logging_after_close_does_not_raise(tmp_path, monkeypatch):
    decoder, worker = recognizer(tmp_path, monkeypatch, {"ready": True, "device": "cuda"}, [])
    decoder.close()
    worker.lines.put(None)
    decoder._write_log("late worker output\n")


def test_server_usage_reads_llama_token_counts_and_timings():
    usage = Recognizer._server_usage({"usage": {"completion_tokens": 21, "prompt_tokens": 180},
                                      "timings": {"prompt_ms": 120.0, "predicted_ms": 380.0}})
    assert usage == {"tokens": 21, "prompt_tokens": 180, "limit": LLAMA_MAX_TOKENS, "seconds": 0.5}
    assert Recognizer._server_usage({}) == {"tokens": None, "prompt_tokens": None, "limit": LLAMA_MAX_TOKENS}
    assert LLAMA_MAX_TOKENS == 512


def test_qwen_asr_sends_audio_and_language_without_translation_scene_context(tmp_path, monkeypatch):
    requests = []

    def respond(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "language Japanese<asr_text>歌う。"}}]})

    def start_server(decoder, *_):
        decoder.url = "http://127.0.0.1:1"
        decoder.client.close()
        decoder.client = httpx.Client(transport=httpx.MockTransport(respond))

    monkeypatch.setattr("koeha.recognition.recognizer.is_ready", lambda *_: True)
    monkeypatch.setattr(Recognizer, "_start_server", start_server)
    scene = "This audio comes from Japanese VTuber and VSinger MEDA."
    decoder = Recognizer(tmp_path, by_id("qwen3-asr"), "ja", scene)
    try:
        # Pure digital silence is skipped immediately without hitting llama-server.
        assert decoder.decode(bytes(64000)) == ""
        assert len(requests) == 1  # only the warmup request
        assert decoder.decode(b"\x00\x10" * 32000) == "歌う。"
    finally:
        decoder.close()

    assert len(requests) == 2
    for payload in requests:
        audio, language = payload["messages"]
        assert audio["role"] == "user" and audio["content"][0]["type"] == "input_audio"
        assert language == {"role": "assistant", "content": "language Japanese<asr_text>"}
        assert payload["cache_prompt"] is True
        assert scene not in json.dumps(payload)


def test_qwen_asr_server_command_uses_tuned_llama_flags(tmp_path, monkeypatch):
    launched = []

    class FakeServer:
        def poll(self):
            return None

        def terminate(self):
            pass

        def wait(self, timeout=None):
            return 0

    def fake_popen(cmd, **kwargs):
        launched.append(cmd)
        return FakeServer()

    def respond(request):
        if request.url.path == "/health":
            return httpx.Response(200)
        return httpx.Response(200, json={"choices": [{"message": {"content": "language None<asr_text>"}}]})

    monkeypatch.setattr("koeha.recognition.recognizer.is_ready", lambda *_: True)
    monkeypatch.setattr("koeha.recognition.recognizer.external_popen", fake_popen)
    real_client = httpx.Client
    monkeypatch.setattr(
        "koeha.recognition.recognizer.httpx.Client",
        lambda **_: real_client(transport=httpx.MockTransport(respond)),
    )
    decoder = Recognizer(tmp_path, by_id("qwen3-asr"), "ja")
    decoder.close()
    assert len(launched) == 1
    cmd = launched[0]
    assert cmd[cmd.index("-c") + 1] == "2048"
    assert cmd[cmd.index("-fa") + 1] == "on"
    assert cmd[cmd.index("-b") + 1] == "1024"
    assert cmd[cmd.index("-ub") + 1] == "1024"
    assert "-t" in cmd and 4 <= int(cmd[cmd.index("-t") + 1]) <= 8


@pytest.mark.parametrize("removed_model", ["parakeet-ja", "fun-asr", "nemotron"])
def test_removed_models_migrate_to_qwen3_asr_on_load(tmp_path, removed_model):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"model": removed_model}), encoding="utf-8")
    loaded = Settings.load(path)
    assert loaded.model == "qwen3-asr"


def run_session(app, tmp_path, monkeypatch, device):
    class Decoder:
        def __init__(self, *_, **__):
            self.device = device
        def decode(self, _):
            return ""
        def close(self):
            pass
    monkeypatch.setenv("KOEHA_DATA_DIR", str(tmp_path))
    monkeypatch.setattr("koeha.app.controller.Recognizer", Decoder)
    monkeypatch.setattr("koeha.app.controller.VoiceDetector", lambda *_, **__: None)
    monkeypatch.setattr("koeha.app.controller.capture", lambda *_: iter(()))
    controller = Controller()
    controller.stop_event = threading.Event()
    messages = []
    controller.error.connect(messages.append)
    controller._run(Settings(), by_id("whisper-large-v3"), None, "")
    return messages


def test_cpu_recognition_is_announced_once(app, tmp_path, monkeypatch):
    assert run_session(app, tmp_path, monkeypatch, "cpu") == [CPU_NOTICE]
    assert CPU_NOTICE in THAI


def test_gpu_and_native_runtimes_show_no_notice(app, tmp_path, monkeypatch):
    assert run_session(app, tmp_path, monkeypatch, "cuda") == []
    assert run_session(app, tmp_path, monkeypatch, "") == []


def test_draft_toggle_during_recognizer_startup_applies_to_the_session(app, tmp_path, monkeypatch):
    initializing, release = threading.Event(), threading.Event()
    draft_states = []

    class Decoder:
        device = "cuda"

        def __init__(self, *args):
            initializing.set()
            assert release.wait(3)

        def close(self):
            pass

    def capture(*args):
        draft_states.append(controller._translator.draft_enabled)
        return iter(())

    monkeypatch.setenv("KOEHA_DATA_DIR", str(tmp_path))
    monkeypatch.setattr("koeha.app.controller.is_ready", lambda *_: True)
    monkeypatch.setattr("koeha.app.controller.Recognizer", Decoder)
    monkeypatch.setattr("koeha.app.controller.VoiceDetector", lambda *_, **__: None)
    monkeypatch.setattr("koeha.app.controller.capture", capture)
    controller = Controller()

    controller.start()
    try:
        assert initializing.wait(3)
        controller.set_draft_translation(False)
    finally:
        release.set()
        controller.thread.join(3)

    assert not controller.thread.is_alive()
    assert draft_states == [False]


def test_cohere_transcribe_2_models_and_transcript_mode_settings():
    full = by_id("cohere-transcribe-2")
    nano = by_id("cohere-transcribe-2-nano")
    assert full.repo == "cstr/cohere-transcribe-2.0-GGUF"
    assert nano.repo == "cstr/cohere-transcribe-2.0-nano-GGUF"
    assert "ja" in full.languages and "ja" in nano.languages

    assert Settings().cohere_transcript_mode == "verbatim"
    Settings(cohere_transcript_mode="clean").validate()
    with pytest.raises(ValueError, match="Cohere transcript mode"):
        Settings(cohere_transcript_mode="invalid").validate()


def test_transcribe_cohere_crispasr_skips_silence_and_decodes_segments():
    from types import SimpleNamespace

    import numpy as np

    calls = []

    class FakeSession:
        def transcribe(self, samples, sample_rate=16000, language=None):
            calls.append((len(samples), sample_rate, language))
            return [
                SimpleNamespace(text="こんにちは", tokens=[SimpleNamespace(text="こん"), SimpleNamespace(text="にちは")]),
                SimpleNamespace(text="世界", tokens=[SimpleNamespace(text="世界")]),
            ]

    worker.USAGE.clear()
    assert worker.transcribe_cohere_crispasr(FakeSession(), np.zeros(16000, dtype=np.float32), "ja") == ""
    assert calls == []
    assert "tokens" not in worker.USAGE

    tone = np.full(16000, 0.25, dtype=np.float32)
    assert worker.transcribe_cohere_crispasr(FakeSession(), tone, "ja") == "こんにちは世界"
    assert calls == [(16000, 16000, "ja")]
    assert worker.USAGE["tokens"] == 3


@pytest.mark.parametrize("model_id, gguf_name", [
    ("cohere-transcribe-2", "cohere-transcribe-2-q8_0.gguf"),
    ("cohere-transcribe-2-nano", "cohere-transcribe-2-nano-q8_0.gguf"),
])
def test_cohere_crispasr_env_applies_lossless_flags_without_overriding_user_env(tmp_path, monkeypatch, model_id, gguf_name):
    env = {"CRISPASR_COHERE_V2_GRAPH_CACHE": "0"}
    worker.apply_cohere_crispasr_env(use_gpu=True, env=env)
    assert env["CRISPASR_COHERE_V2_GRAPH_CACHE"] == "0"
    assert env["CRISPASR_COHERE_V2_GQA_BROADCAST"] == "1"
    assert env["CRISPASR_COHERE_V2_FUSED_GLU"] == "1"
    assert env["CRISPASR_MEL_PROJECTION_PARALLEL"] == "1"

    cpu_env = {}
    worker.apply_cohere_crispasr_env(use_gpu=False, env=cpu_env)
    assert cpu_env == {"CRISPASR_MEL_PROJECTION_PARALLEL": "1"}

    # Recognizer passes the lossless flags in subprocess env when launching a Cohere GGUF worker.
    gguf_dir = tmp_path / "models" / model_id
    gguf_dir.mkdir(parents=True)
    (gguf_dir / gguf_name).write_bytes(b"GGUF")
    captured_kwargs = {}
    fake = FakeWorker({"ready": True, "device": "cuda"}, [])

    def fake_popen(cmd, **kwargs):
        captured_kwargs.update(kwargs)
        return fake

    monkeypatch.setattr("koeha.recognition.recognizer.is_ready", lambda *_: True)
    monkeypatch.setattr("koeha.recognition.recognizer.cohere_worker_python", lambda: tmp_path / "python.exe")
    monkeypatch.setattr("koeha.recognition.recognizer.external_popen", fake_popen)
    decoder = Recognizer(tmp_path, by_id(model_id), "ja")
    try:
        assert "env" in captured_kwargs
        for key, value in worker.COHERE_CRISP_GPU_ENV.items():
            assert captured_kwargs["env"].get(key) == value
    finally:
        decoder.close()
        fake.lines.put(None)


def test_transcribe_cohere_transcribe_uses_greedy_decoding_and_skips_silence():
    import numpy as np

    calls = []

    class Inputs(dict):
        def to(self, device, dtype=None):
            calls.append(("to", device, dtype))
            return self

    class Processor:
        def apply_transcription_request(self, audio, language, transcript_mode):
            calls.append(("apply", len(audio), language, transcript_mode))
            return Inputs(input_ids=np.zeros((1, 6), dtype=np.int64), audio_chunk_index=[(0, 0)])

        def decode(self, generated, skip_special_tokens=True, audio_chunk_index=None):
            calls.append(("decode", skip_special_tokens, audio_chunk_index))
            return ["こんにちは世界"]

    class Model:
        dtype = "bfloat16"

        def generate(self, **kwargs):
            calls.append(("generate", kwargs["do_sample"], "return_alignment_logits" in kwargs))
            return np.zeros((1, 12), dtype=np.int64)

    # Pure silence returns "" immediately without calling the model.
    assert worker.transcribe_cohere_transcribe(Model(), Processor(), np.zeros(16000, dtype=np.float32), "ja", "cuda") == ""
    assert calls == []

    # Active audio uses apply_transcription_request, greedy decoding, and decode without alignment.
    tone = np.full(16000, 0.25, dtype=np.float32)
    text = worker.transcribe_cohere_transcribe(
        Model(), Processor(), tone, "ja", "cuda", transcript_mode="verbatim"
    )
    assert text == "こんにちは世界"
    assert calls == [
        ("apply", 16000, "ja", "verbatim"),
        ("to", "cuda", "bfloat16"),
        ("generate", False, False),
        ("decode", True, [(0, 0)]),
    ]


def test_controller_switches_audio_sources_live_without_reloading_model(app, tmp_path, monkeypatch):
    import numpy as np

    from koeha.audio.applications import Application

    recognizer_inits = []
    decoded = []
    capture_events = []
    stage1_ready = threading.Event()
    stage2_ready = threading.Event()
    stage3_ready = threading.Event()
    edge = Application(1234, r"C:\Edge\msedge.exe", "Microsoft Edge")
    tone_a = np.full(3456, 2100, dtype="<i2").tobytes()  # 216 ms, including a partial frame
    tone_b = np.full(320, 3200, dtype="<i2").tobytes() * 25  # 0.5s
    tone_c = np.full(320, 4300, dtype="<i2").tobytes() * 25  # 0.5s

    class Decoder:
        device = "cuda"

        def __init__(self, *args, **kwargs):
            recognizer_inits.append(True)

        def decode(self, pcm):
            val = int(np.frombuffer(pcm, dtype="<i2")[0])
            decoded.append(pcm)
            return f"decoded-{val}"

        def close(self):
            pass

    def fake_capture(source, device, stop, device_name=""):
        capture_events.append(("open", source, device, device_name))
        try:
            if source == "system":
                yield tone_a
                stage1_ready.set()
            else:
                yield tone_b
                stage2_ready.set()
            while not stop.is_set():
                threading.Event().wait(0.01)
            if source == "system":
                raise RuntimeError("The audio device stopped delivering input")
        finally:
            capture_events.append(("close", source, device, device_name))

    def fake_capture_application(application, stop):
        capture_events.append(("open", "application", application.pid, application.name))
        try:
            yield tone_c
            stage3_ready.set()
            while not stop.is_set():
                threading.Event().wait(0.01)
        finally:
            capture_events.append(("close", "application", application.pid, application.name))

    monkeypatch.setenv("KOEHA_DATA_DIR", str(tmp_path))
    monkeypatch.setattr("koeha.app.controller.is_ready", lambda *_: True)
    monkeypatch.setattr("koeha.app.controller.application_audio_supported", lambda: True)
    monkeypatch.setattr("koeha.app.controller.Recognizer", Decoder)
    monkeypatch.setattr("koeha.app.controller.VoiceDetector", lambda *_, **__: None)
    monkeypatch.setattr("koeha.app.controller.capture", fake_capture)
    monkeypatch.setattr("koeha.app.controller.capture_application", fake_capture_application)

    controller = Controller()
    errors = []
    controller.error.connect(errors.append)
    controller.start()
    try:
        assert stage1_ready.wait(3)
        assert controller.switch_audio_input("microphone", 4, "USB Mic")
        assert stage2_ready.wait(3)
        assert controller.switch_audio_input("application", application=edge)
        assert stage3_ready.wait(3)
    finally:
        controller.stop()
        controller.thread.join(5)

    assert not controller.thread.is_alive()
    assert errors == []
    assert len(recognizer_inits) == 1
    assert capture_events == [
        ("open", "system", None, ""),
        ("close", "system", None, ""),
        ("open", "microphone", 4, "USB Mic"),
        ("close", "microphone", 4, "USB Mic"),
        ("open", "application", edge.pid, edge.name),
        ("close", "application", edge.pid, edge.name),
    ]
    assert decoded == [tone_a, tone_b, tone_c]


def test_controller_audio_switch_during_loading_opens_latest_source(app, tmp_path, monkeypatch):
    initializing, release = threading.Event(), threading.Event()
    opened = []

    class Decoder:
        device = "cuda"

        def __init__(self, *args, **kwargs):
            initializing.set()
            assert release.wait(3)

        def decode(self, _):
            return ""

        def close(self):
            pass

    def fake_capture(source, device, stop, device_name=""):
        opened.append((source, device, device_name))
        return iter(())

    monkeypatch.setenv("KOEHA_DATA_DIR", str(tmp_path))
    monkeypatch.setattr("koeha.app.controller.is_ready", lambda *_: True)
    monkeypatch.setattr("koeha.app.controller.Recognizer", Decoder)
    monkeypatch.setattr("koeha.app.controller.VoiceDetector", lambda *_, **__: None)
    monkeypatch.setattr("koeha.app.controller.capture", fake_capture)

    controller = Controller()
    controller.start()
    try:
        assert initializing.wait(3)
        assert controller.switch_audio_input("microphone", 2, "Headset Mic")
    finally:
        release.set()
        controller.thread.join(5)

    assert not controller.thread.is_alive()
    assert opened == [("microphone", 2, "Headset Mic")]


@pytest.mark.parametrize("when", ["startup", "loading", "listening", "after_open"])
def test_controller_recovers_only_after_failed_audio_switch(app, tmp_path, monkeypatch, when):
    from PySide6.QtTest import QTest

    from koeha.audio.applications import Application

    closed_app = Application(9999, r"C:\Closed\app.exe", "Closed App")
    first_ready = threading.Event()
    release = threading.Event()
    error_emitted = threading.Event()
    recovered_ready = threading.Event()
    errors = []

    class Decoder:
        device = "cuda"

        def __init__(self, *args, **kwargs):
            if when == "loading":
                first_ready.set()
                assert release.wait(3)

        def decode(self, _):
            return ""

        def close(self):
            pass

    def fake_capture(source, device, stop, device_name=""):
        if source == "system":
            first_ready.set()
        else:
            recovered_ready.set()
        while not stop.is_set():
            threading.Event().wait(0.01)
        if False:
            yield b""

    def failing_app_capture(application, stop):
        if when == "after_open":
            # Process loopback ends normally if the selected process exits during capture.
            yield bytes(640)
            return
        raise RuntimeError("The selected application closed. Choose an application in Live.")

    monkeypatch.setenv("KOEHA_DATA_DIR", str(tmp_path))
    monkeypatch.setattr("koeha.app.controller.is_ready", lambda *_: True)
    monkeypatch.setattr("koeha.app.controller.application_audio_supported", lambda: True)
    monkeypatch.setattr("koeha.app.controller.Recognizer", Decoder)
    monkeypatch.setattr("koeha.app.controller.VoiceDetector", lambda *_, **__: None)
    monkeypatch.setattr("koeha.app.controller.capture", fake_capture)
    monkeypatch.setattr("koeha.app.controller.capture_application", failing_app_capture)

    controller = Controller()

    def on_error(msg):
        errors.append(msg)
        error_emitted.set()

    controller.error.connect(on_error)
    if when == "startup":
        controller.settings.source = "application"
        controller.start(application=closed_app)
    else:
        controller.start()
    try:
        if when != "startup":
            assert first_ready.wait(3)
            assert controller.switch_audio_input("application", application=closed_app)
            release.set()
        for _ in range(300):
            if error_emitted.is_set():
                break
            QTest.qWait(10)
        assert error_emitted.is_set()
        if when == "startup":
            controller.thread.join(3)
            assert not controller.thread.is_alive()
        else:
            # A failed switch lets the user pick a working source without reloading models.
            assert controller.switch_audio_input("microphone", 3, "USB Mic")
            assert recovered_ready.wait(3)
    finally:
        release.set()
        controller.stop()
        controller.thread.join(5)

    assert not controller.thread.is_alive()
    assert errors == ["The selected application closed. Choose an application in Live."]
