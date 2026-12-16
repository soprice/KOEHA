"""Tests for the built-in Gemma 4 E4B local translation server, runtime, and controller lifecycle."""
import json
import threading
import zipfile
from types import SimpleNamespace

import httpx
import pytest

from koeha.app.controller import Controller
from koeha.core.settings import MUSIC_VOCAL_VAD, Settings
from koeha.models import catalog as models
from koeha.models import engines
from koeha.translation.connection_profiles import BUILTIN_PROVIDER, ConnectionProfile
from koeha.translation.connections_panel import TranslationConnections
from koeha.translation.local_server import (
    LOCAL_BATCH_SIZE,
    LOCAL_CTX_SIZE,
    LOCAL_PARALLEL_SLOTS,
    LocalTranslationServer,
)


def _stage_translation_model(root, *, cuda=True, vulkan=False):
    model = models.by_id(models.BUILTIN_TRANSLATION_MODEL_ID)
    folder = root / "models" / model.id
    folder.mkdir(parents=True, exist_ok=True)
    gguf_name = next(iter(models.GEMMA4_E4B_FILES))
    (folder / gguf_name).write_bytes(b"GGUF-stub")
    (folder / "ready.json").write_text(
        json.dumps({"revision": model.revision, "files": [gguf_name]}), encoding="utf-8"
    )
    if cuda:
        cuda_dir = root / "runtimes/llama-cuda"
        cuda_dir.mkdir(parents=True, exist_ok=True)
        (cuda_dir / "llama-server.exe").write_bytes(b"cuda-server")
    if vulkan:
        vk_dir = root / "runtimes/llama"
        vk_dir.mkdir(parents=True, exist_ok=True)
        (vk_dir / "llama-server.exe").write_bytes(b"vulkan-server")
    return model


def test_builtin_translation_model_excludes_mmproj_and_pins_sha256():
    expected_files = {
        models.BUILTIN_TRANSLATION_MODEL_ID: ["Gemma-4-E4B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf"],
        models.BUILTIN_TRANSLATION_E2B_MODEL_ID: ["Gemma-4-E2B-Uncensored-HauhauCS-Aggressive-Q4_K_P.gguf"],
        models.BUILTIN_TRANSLATION_QWEN35_4B_MODEL_ID: ["Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf"],
    }
    assert {m.id for m in models.TRANSLATION_MODELS} == set(expected_files)
    for model_id, expected_names in expected_files.items():
        model = models.by_id(model_id)
        assert models.is_translation_model(model)
        assert model.id not in {m.id for m in models.MODELS}
        files = models._model_files(model, [])
        assert list(files) == expected_names
        assert not any("mmproj" in name.lower() for name in files)
        assert all(len(digest) == 64 for digest in files.values())
    for archives in models.LLAMA_CUDA_ARCHIVES.values():
        assert all(len(digest) == 64 for _, digest in archives)


def test_translation_model_readiness_prefers_cuda_and_falls_back_to_vulkan(tmp_path, monkeypatch):
    model = _stage_translation_model(tmp_path, cuda=True, vulkan=True)
    monkeypatch.setattr(models, "llama_cuda_variant", lambda: "cuda-13.4")
    # Translation models never require Silero VAD.
    assert models.is_ready(tmp_path, model)
    exe, backend = models.translation_server_executable(tmp_path)
    assert backend == "cuda" and exe.parent.name == "llama-cuda"

    # When no NVIDIA CUDA driver is present, fall back cleanly to Vulkan llama-server.
    monkeypatch.setattr(models, "llama_cuda_variant", lambda: None)
    assert models.is_ready(tmp_path, model)
    exe, backend = models.translation_server_executable(tmp_path)
    assert backend == "vulkan" and exe.parent.name == "llama"

    # Damaged CUDA runtime also falls back to healthy Vulkan runtime.
    monkeypatch.setattr(models, "llama_cuda_variant", lambda: "cuda-13.4")
    (tmp_path / "runtimes/llama-cuda/health.json").write_text(json.dumps({"healthy": False}))
    exe, backend = models.translation_server_executable(tmp_path)
    assert backend == "vulkan" and exe.parent.name == "llama"


@pytest.mark.parametrize("backend, expected_kv", [("cuda", "q8_0"), ("vulkan", "f16")])
def test_local_translation_server_command_disables_thinking_and_mmproj(tmp_path, backend, expected_kv):
    cmd = LocalTranslationServer.build_command(
        tmp_path / "llama-server.exe", tmp_path / "gemma.gguf", 51234, backend=backend
    )
    assert "--mmproj" not in cmd
    assert cmd[cmd.index("--reasoning") + 1] == "off"
    assert cmd[cmd.index("--reasoning-budget") + 1] == "0"
    assert cmd[cmd.index("-c") + 1] == str(LOCAL_CTX_SIZE)
    assert cmd[cmd.index("--parallel") + 1] == str(LOCAL_PARALLEL_SLOTS)
    assert "--kv-unified" in cmd
    assert cmd[cmd.index("--cache-type-k") + 1] == expected_kv
    assert cmd[cmd.index("--cache-type-v") + 1] == expected_kv
    assert cmd[cmd.index("-b") + 1] == str(LOCAL_BATCH_SIZE)
    assert cmd[cmd.index("-ub") + 1] == str(LOCAL_BATCH_SIZE)
    assert cmd[cmd.index("-fa") + 1] == "on"
    assert "--no-webui" in cmd and "--jinja" in cmd


@pytest.mark.parametrize("backend, expected_kv", [("cuda", "q8_0"), ("vulkan", "f16")])
def test_local_translation_server_tunes_qwen35_hybrid_slots_and_sampling(tmp_path, backend, expected_kv):
    cmd = LocalTranslationServer.build_command(
        tmp_path / "llama-server.exe",
        tmp_path / "qwen35.gguf",
        51234,
        backend=backend,
        model_id=models.BUILTIN_TRANSLATION_QWEN35_4B_MODEL_ID,
    )
    assert "--no-kv-unified" in cmd
    assert "--kv-unified" not in cmd
    assert cmd[cmd.index("--cache-type-k") + 1] == expected_kv
    assert cmd[cmd.index("--cache-type-v") + 1] == expected_kv
    assert cmd[cmd.index("--reasoning") + 1] == "off"
    assert cmd[cmd.index("--reasoning-budget") + 1] == "0"
    assert cmd[cmd.index("--temp") + 1] == "0.3"
    assert cmd[cmd.index("--top-p") + 1] == "0.8"
    assert cmd[cmd.index("--top-k") + 1] == "20"
    assert cmd[cmd.index("--min-p") + 1] == "0"
    assert cmd[cmd.index("--repeat-penalty") + 1] == "1.0"
    assert cmd[cmd.index("--presence-penalty") + 1] == "0.2"


def test_translator_applies_qwen35_penalties_without_changing_gemma(monkeypatch):
    from koeha.core.events import Caption
    from koeha.translation.translator import Translator

    monkeypatch.setattr("koeha.translation.translator.get_key", lambda _: "")
    captured = {}

    for model_id in (models.BUILTIN_TRANSLATION_MODEL_ID, models.BUILTIN_TRANSLATION_QWEN35_4B_MODEL_ID):
        profile = ConnectionProfile(
            "builtin", "Built-in Local (KOEHA)", BUILTIN_PROVIDER, "http://127.0.0.1:8080/v1", model_id
        )
        settings = Settings(
            target="th",
            translation_profile=profile.id,
            translation_profiles=[profile],
            translation_url=profile.url,
            translation_model=model_id,
        )
        translator = Translator(settings, lambda _: None, lambda _: None, url_override="http://127.0.0.1:45678/v1")
        translator.client.close()

        def respond(request, *, mid=model_id):
            captured[mid] = json.loads(request.content)
            return httpx.Response(200, json={"choices": [{"message": {"content": "สวัสดี"}}]})

        translator.client = httpx.Client(transport=httpx.MockTransport(respond))
        translator.submit(Caption(1, 0, 1, "こんにちは", True))
        translator.close()

    gemma_payload = captured[models.BUILTIN_TRANSLATION_MODEL_ID]
    assert gemma_payload["frequency_penalty"] == 0.1
    assert gemma_payload["repetition_penalty"] == 1.05
    assert "presence_penalty" not in gemma_payload
    assert gemma_payload["cache_prompt"] is True

    qwen_payload = captured[models.BUILTIN_TRANSLATION_QWEN35_4B_MODEL_ID]
    assert qwen_payload["presence_penalty"] == 0.2
    assert qwen_payload["repetition_penalty"] == 1.0
    assert qwen_payload["top_k"] == 20
    assert qwen_payload["min_p"] == 0.0
    assert "frequency_penalty" not in qwen_payload
    assert qwen_payload["cache_prompt"] is True


def test_local_translation_server_starts_warms_prompt_and_terminates_on_close(tmp_path, monkeypatch):
    model = _stage_translation_model(tmp_path, cuda=True)
    monkeypatch.setattr(models, "llama_cuda_variant", lambda: "cuda-13.4")
    launched = []
    requests = []

    class FakeProc:
        def __init__(self):
            self.terminated = False

        def poll(self):
            return 0 if self.terminated else None

        def terminate(self):
            self.terminated = True

        def wait(self, timeout=None):
            return 0

    proc = FakeProc()

    def fake_popen(cmd, **kwargs):
        launched.append(cmd)
        return proc

    def respond(request):
        requests.append((request.method, request.url.path, json.loads(request.content) if request.content else None))
        if request.url.path == "/health":
            return httpx.Response(200)
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    monkeypatch.setattr("koeha.translation.local_server.external_popen", fake_popen)
    real_client = httpx.Client
    monkeypatch.setattr(
        "koeha.translation.local_server.httpx.Client",
        lambda **_: real_client(transport=httpx.MockTransport(respond)),
    )

    server = LocalTranslationServer(tmp_path, model)
    try:
        assert server.backend == "cuda"
        assert server.url.startswith("http://127.0.0.1:") and server.url.endswith("/v1")
        server.warmup("Translate Japanese to Thai.")
        assert len(launched) == 1
        assert requests[-1][1] == "/v1/chat/completions"
        assert requests[-1][2]["max_tokens"] == 1
        assert requests[-1][2]["cache_prompt"] is True
        assert requests[-1][2]["messages"][0] == {"role": "system", "content": "Translate Japanese to Thai."}
    finally:
        server.close()

    assert proc.terminated


def test_controller_runs_builtin_translation_in_parallel_and_closes_on_stop(app, tmp_path, monkeypatch):
    asr_model = models.by_id("cohere-transcribe-2")
    _stage_translation_model(tmp_path, cuda=True)
    kim_path = tmp_path / "vocal" / "Kim_Vocal_2.onnx"
    kim_path.parent.mkdir(parents=True)
    kim_path.write_bytes(b"fake-onnx")
    monkeypatch.setenv("KOEHA_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(models, "llama_cuda_variant", lambda: "cuda-13.4")

    events = []
    translator_urls = []
    server_started = threading.Event()
    server_closed = threading.Event()

    class FakeLocalServer:
        url = "http://127.0.0.1:45678/v1"

        def __init__(self, root, model, cancel=lambda: False):
            events.append(("server_init", model.id))
            server_started.set()

        def warmup(self, prompt):
            events.append(("server_warmup", bool(prompt)))

        def close(self):
            events.append(("server_close",))
            server_closed.set()

    class FakeRecognizer:
        device = "cuda"
        has_worker_vocal = True

        def __init__(self, root, model, language, context="", status=lambda _: None, cancel=lambda: False, **kwargs):
            # Built-in server should already be starting in parallel with Recognizer.
            assert server_started.wait(3.0)
            events.append(("recognizer_init", kwargs.get("vocal_model")))

        def separate(self, pcm):
            return pcm

        def decode(self, pcm):
            return ""

        def close(self):
            events.append(("recognizer_close",))

    class FakeTranslator:
        def __init__(self, settings, on_caption, on_error, *, url_override=None):
            translator_urls.append(url_override)
            self.draft_enabled = settings.draft_translation

        def set_draft_enabled(self, enabled):
            self.draft_enabled = enabled

        def submit(self, *args, **kwargs):
            pass

        def close(self):
            events.append(("translator_close",))

    monkeypatch.setattr("koeha.app.controller.is_ready", lambda *_: True)
    monkeypatch.setattr("koeha.app.controller.ensure_kim_vocal_2", lambda *_, **__: kim_path)
    monkeypatch.setattr("koeha.app.controller.LocalTranslationServer", FakeLocalServer)
    monkeypatch.setattr("koeha.app.controller.Recognizer", FakeRecognizer)
    monkeypatch.setattr("koeha.app.controller.Translator", FakeTranslator)
    monkeypatch.setattr("koeha.app.controller.VoiceDetector", lambda *_, **__: None)
    monkeypatch.setattr("koeha.app.controller.capture", lambda *_: iter(()))

    profile = ConnectionProfile(
        "builtin-local", "Built-in Local", BUILTIN_PROVIDER,
        "http://127.0.0.1:8080/v1", models.BUILTIN_TRANSLATION_MODEL_ID,
    )
    settings = Settings(
        model=asr_model.id,
        vad_profile=MUSIC_VOCAL_VAD,
        target="th",
        translation_profile=profile.id,
        translation_profiles=[profile],
        translation_url=profile.url,
        translation_model=profile.model,
    )
    controller = Controller()
    controller.save(settings)
    errors = []
    controller.error.connect(errors.append)
    controller.start()
    controller.thread.join(5)

    assert not errors
    assert translator_urls == ["http://127.0.0.1:45678/v1"]
    assert ("recognizer_init", kim_path) in events
    assert ("server_warmup", True) in events
    assert server_closed.is_set()
    assert events.index(("translator_close",)) < events.index(("server_close",))


def test_controller_refuses_start_when_builtin_translation_model_not_downloaded(app, tmp_path, monkeypatch):
    monkeypatch.setenv("KOEHA_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(
        "koeha.app.controller.is_ready",
        lambda root, model: not models.is_translation_model(model),
    )
    profile = ConnectionProfile(
        "builtin-local", "Built-in Local", BUILTIN_PROVIDER,
        "http://127.0.0.1:8080/v1", models.BUILTIN_TRANSLATION_MODEL_ID,
    )
    settings = Settings(
        target="th",
        translation_profile=profile.id,
        translation_profiles=[profile],
        translation_url=profile.url,
        translation_model=profile.model,
    )
    controller = Controller()
    controller.save(settings)
    errors = []
    controller.error.connect(errors.append)
    controller.start()
    assert controller.thread is None
    assert errors and "built-in translation model" in errors[0]


def test_builtin_local_is_default_translation_profile_for_fresh_settings():
    fresh = Settings()
    assert fresh.translation_profile == "builtin"
    assert len(fresh.translation_profiles) == 1
    assert fresh.translation_profiles[0].provider == BUILTIN_PROVIDER
    assert fresh.translation_profiles[0].model == models.BUILTIN_TRANSLATION_MODEL_ID
    assert fresh.translation_model == models.BUILTIN_TRANSLATION_MODEL_ID


def test_builtin_connection_profile_ui_disables_endpoint_and_probes_locally(app, tmp_path, monkeypatch):
    monkeypatch.setattr("koeha.translation.connections_panel.get_key", lambda _: "")
    monkeypatch.setattr("koeha.translation.connections_panel.save_key", lambda *_: None)
    monkeypatch.setattr(models, "llama_cuda_variant", lambda: "cuda-13.4")

    warps = []
    editor = TranslationConnections(Settings(), root=tmp_path)
    editor.openModelsRequested.connect(warps.append)
    try:
        assert editor.provider.currentData() == BUILTIN_PROVIDER
        assert not editor.endpoint.isEnabled()
        assert not editor.api_key.isEnabled()
        assert editor.model.currentText() == models.BUILTIN_TRANSLATION_MODEL_ID
        assert "Not installed" in editor.status.text()
        assert "5.34 GB" in editor.status.text()
        assert editor.load_button.text() == "Go to Models"
        editor.load_models()
        assert warps == [models.BUILTIN_TRANSLATION_MODEL_ID]

        # Switching to the 6 GB GPU Gemma 4 E2B and Qwen 3.5 4B models updates the size hint dynamically.
        editor.model.setEditText(models.BUILTIN_TRANSLATION_E2B_MODEL_ID)
        assert "3.45 GB" in editor.status.text()
        assert editor.load_button.text() == "Go to Models"

        editor.model.setEditText(models.BUILTIN_TRANSLATION_QWEN35_4B_MODEL_ID)
        assert "2.71 GB" in editor.status.text()
        assert editor.load_button.text() == "Go to Models"

        editor.model.setEditText(models.BUILTIN_TRANSLATION_MODEL_ID)
        _stage_translation_model(tmp_path, cuda=True)
        editor.load_models()
        assert "Ready" in editor.status.text()
        assert editor.load_button.text() == "Check status"
        assert warps == [models.BUILTIN_TRANSLATION_MODEL_ID]
    finally:
        editor.close()


def test_live_start_warps_to_models_when_builtin_translation_not_downloaded(studio, monkeypatch):
    # Make the ASR model appear ready while the default built-in translation model is not installed.
    monkeypatch.setattr(
        "koeha.live.page.is_ready",
        lambda root, model: not models.is_translation_model(model),
    )
    studio.target.setCurrentIndex(studio.target.findData("th"))
    assert studio.live_translation_load.text() == "Go to Models"
    assert "Not installed" in studio.live_translation_status.toolTip()

    # Clicking the Go to Models button directly on Live Setup warps to the Models page.
    studio.live_translation_load.click()
    assert studio.pages.currentIndex() == 1

    # Return to Live, click Start Live, and accept the download alert -> warps to Models without starting.
    studio.navigate(0)
    prompts = []
    monkeypatch.setattr(
        studio,
        "_prompt_builtin_translation_download",
        lambda model: prompts.append(model.id) or True,
    )
    studio.toggle_live()
    assert prompts == [models.BUILTIN_TRANSLATION_MODEL_ID]
    assert studio.controller.thread is None
    assert studio.pages.currentIndex() == 1

    # Cancelling the alert stays on Live and offers a 1-click Go to Models button on the banner.
    studio.navigate(0)
    monkeypatch.setattr(studio, "_prompt_builtin_translation_download", lambda model: False)
    studio.toggle_live()
    assert studio.controller.thread is None
    assert studio.pages.currentIndex() == 0
    assert not studio.banner.isHidden()
    assert not studio.banner.action.isHidden()
    assert studio.banner.action.text() == "Go to Models"
    studio.banner.action.click()
    assert studio.pages.currentIndex() == 1
    assert studio.banner.isHidden()


def test_llama_cuda_engine_check_repairs_missing_dll_and_deletes_cleanly(tmp_path, monkeypatch):
    variant = "cuda-13.4"
    dl = tmp_path / "downloads"
    dl.mkdir()
    main_zip = dl / f"llama-{models.RUNTIME_TAG}-bin-win-{variant}-x64.zip"
    cudart_zip = dl / f"cudart-llama-bin-win-{variant}-x64.zip"
    with zipfile.ZipFile(main_zip, "w") as z:
        z.writestr("llama-server.exe", b"cuda-exe")
        z.writestr("ggml-cuda.dll", b"cuda-ggml")
    with zipfile.ZipFile(cudart_zip, "w") as z:
        z.writestr("cudart64_13.dll", b"cudart-dll")

    patched = {
        variant: (
            (main_zip.name, models.sha256(main_zip)),
            (cudart_zip.name, models.sha256(cudart_zip)),
        ),
    }
    monkeypatch.setattr(models, "LLAMA_CUDA_ARCHIVES", patched)
    monkeypatch.setattr(engines, "LLAMA_CUDA_ARCHIVES", patched)
    monkeypatch.setattr(models, "llama_cuda_variant", lambda: variant)
    monkeypatch.setattr(engines, "llama_cuda_variant", lambda: variant)
    monkeypatch.setattr(engines.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0))

    runtime_dir = tmp_path / "runtimes/llama-cuda"
    runtime_dir.mkdir(parents=True)
    (runtime_dir / "llama-server.exe").write_bytes(b"cuda-exe")
    (runtime_dir / "ggml-cuda.dll").write_bytes(b"cuda-ggml")
    (runtime_dir / "variant.json").write_text(json.dumps({"tag": models.RUNTIME_TAG, "variant": variant}))

    before = engines.check_engine(tmp_path, "llama-cuda")
    assert not before.healthy
    assert [i["path"] for i in before.issues] == ["cudart64_13.dll"]

    monkeypatch.setattr(engines, "download", lambda *a, **k: None)
    after = engines.repair_engine(tmp_path, "llama-cuda")
    assert after.healthy and (runtime_dir / "cudart64_13.dll").read_bytes() == b"cudart-dll"

    engines.delete_engine(tmp_path, "llama-cuda")
    assert not runtime_dir.exists()
    assert not main_zip.exists() and not cudart_zip.exists()
