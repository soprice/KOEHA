import hashlib
import os
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

from koeha.audio import vocal
from koeha.audio.pipeline import LivePipeline, filter_vocal_band
from koeha.core.events import AudioWindow
from koeha.core.settings import MUSIC_VOCAL_VAD, SPEECH_VAD, Settings


def stub_kim_onnx(monkeypatch, *, providers=("CPUExecutionProvider",), transform=None):
    """Stub onnxruntime.InferenceSession for Kim Vocal 2 shape and roundtrip tests."""
    calls = []

    class FakeSession:
        def __init__(self, path, options=None, providers=None):
            self.path = path
            self.providers = list(providers or ["CPUExecutionProvider"])

        def get_providers(self):
            return self.providers

        def get_inputs(self):
            return [SimpleNamespace(name="input")]

        def run(self, outputs, feeds):
            tensor = feeds["input"]
            calls.append(tensor.shape)
            assert tensor.shape == (1, 4, vocal.MDX_DIM_F, vocal.MDX_DIM_T)
            assert tensor.dtype == np.float32
            out = transform(tensor) if transform is not None else tensor.copy()
            return [out]

    monkeypatch.setattr(vocal.ort, "get_available_providers", lambda: list(providers))
    monkeypatch.setattr(vocal.ort, "InferenceSession", FakeSession)
    return calls


def test_vocal_separator_identity_roundtrip_preserves_vocal_signal(monkeypatch):
    calls = stub_kim_onnx(monkeypatch)
    sep = vocal.VocalSeparator("Kim_Vocal_2.onnx")
    assert not sep.using_gpu

    t = np.arange(16000 * 2, dtype=np.float32) / 16000.0
    src = np.rint(10000.0 * np.sin(2 * np.pi * 600.0 * t)).astype("<i2")
    out_bytes = sep.separate(src.tobytes(), rate=16000)
    out = np.frombuffer(out_bytes, dtype="<i2").astype(np.float32)

    assert len(calls) == 1
    assert len(out) == len(src)
    # Interior correlation should be near 1.0 and amplitude scaled by MDX_COMPENSATE (~1.009).
    inner = slice(2000, -2000)
    corr = np.corrcoef(src[inner].astype(np.float32), out[inner])[0, 1]
    assert corr > 0.995
    assert np.sqrt(np.mean(out[inner] ** 2)) == pytest.approx(
        np.sqrt(np.mean(src[inner].astype(np.float32) ** 2)) * vocal.MDX_COMPENSATE, rel=0.05
    )


def test_vocal_separator_chunks_long_audio_and_handles_silence(monkeypatch):
    calls = stub_kim_onnx(monkeypatch, providers=("CUDAExecutionProvider", "CPUExecutionProvider"))
    sep = vocal.VocalSeparator("Kim_Vocal_2.onnx")
    assert sep.using_gpu

    # 7.0 s at 44.1 kHz exceeds a single 256-frame (~5.92 s) MDX-Net chunk.
    t = np.arange(16000 * 7, dtype=np.float32) / 16000.0
    src = np.rint(8000.0 * np.sin(2 * np.pi * 440.0 * t)).astype("<i2")
    out_bytes = sep.separate(src.tobytes(), rate=16000)
    assert len(calls) >= 2
    assert len(out_bytes) == len(src.tobytes())

    assert sep.separate(b"") == b""
    assert sep.separate(bytes(640)) == bytes(640)


def test_vocal_separator_wet_dry_mix_retains_20_percent_original(monkeypatch):
    stub_kim_onnx(monkeypatch, transform=np.zeros_like)
    sep = vocal.VocalSeparator("Kim_Vocal_2.onnx")

    t = np.arange(16000, dtype=np.float32) / 16000.0
    src = np.rint(10000.0 * np.sin(2 * np.pi * 500.0 * t)).astype("<i2")
    out = np.frombuffer(sep.separate(src.tobytes(), rate=16000), dtype="<i2").astype(np.float32)
    expected = src.astype(np.float32) * vocal.VOCAL_DRY_MIX
    np.testing.assert_allclose(out, expected, atol=1.5)


def test_live_pipeline_routes_music_vocal_windows_through_separator():
    t = np.arange(16000, dtype=np.float32) / 16000.0
    raw = np.rint(6000 * np.sin(2 * np.pi * 50 * t) + 6000 * np.sin(2 * np.pi * 600 * t)).astype("<i2").tobytes()
    separated = b"\x01\x02" * (len(raw) // 2)

    class StubSeparator:
        def __init__(self, using_gpu):
            self.using_gpu = using_gpu
            self.calls = 0

        def separate(self, pcm):
            self.calls += 1
            return separated

    preview = AudioWindow(1, 0.0, 1.0, raw, False)
    final = AudioWindow(1, 0.0, 1.0, raw, True)

    # CPU separator: previews use fast bandpass EQ, finals use Kim Vocal 2.
    cpu_sep = StubSeparator(using_gpu=False)
    cpu_pipe = LivePipeline(Settings(vad_profile=MUSIC_VOCAL_VAD), None, lambda _: None, separator=cpu_sep)
    assert cpu_pipe._prepare_audio(preview) == filter_vocal_band(raw)
    assert cpu_sep.calls == 0
    assert cpu_pipe._prepare_audio(final) == separated
    assert cpu_sep.calls == 1

    # GPU separator: both previews and finals use Kim Vocal 2.
    gpu_sep = StubSeparator(using_gpu=True)
    gpu_pipe = LivePipeline(Settings(vad_profile=MUSIC_VOCAL_VAD), None, lambda _: None, separator=gpu_sep)
    assert gpu_pipe._prepare_audio(preview) == separated
    assert gpu_pipe._prepare_audio(final) == separated
    assert gpu_sep.calls == 2

    # Speech mode: never calls separator or vocal EQ.
    speech_sep = StubSeparator(using_gpu=True)
    speech_pipe = LivePipeline(Settings(vad_profile=SPEECH_VAD), None, lambda _: None, separator=speech_sep)
    assert speech_pipe._prepare_audio(final) == raw
    assert speech_sep.calls == 0


def test_load_music_separator_downloads_verified_model_and_falls_back_when_offline(tmp_path, monkeypatch):
    downloaded = []
    statuses = []

    def fake_download(url, target, expected, *args, **kwargs):
        downloaded.append((url, target, expected))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"fake-onnx")

    stub_kim_onnx(monkeypatch)
    monkeypatch.setattr(vocal, "download", fake_download)

    sep = vocal.load_music_separator(tmp_path, status=statuses.append)
    assert isinstance(sep, vocal.VocalSeparator)
    assert downloaded == [(vocal.KIM_VOCAL_2_URL, vocal.kim_vocal_2_path(tmp_path), vocal.KIM_VOCAL_2_SHA256)]
    assert statuses == [
        "Downloading vocal separator (Kim Vocal 2)",
        "Loading vocal separator (Kim Vocal 2)",
    ]

    # Falling back from a worker to local separation reuses this session's verified file.
    fallback = vocal.load_music_separator(tmp_path, verified_path=vocal.kim_vocal_2_path(tmp_path))
    assert isinstance(fallback, vocal.VocalSeparator)
    assert len(downloaded) == 1

    # Offline failure falls back cleanly to None instead of crashing the session.
    def offline_download(*args, **kwargs):
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(vocal, "download", offline_download)
    assert vocal.load_music_separator(tmp_path / "offline") is None


def test_live_pipeline_overlaps_vocal_prep_and_decode_in_order():
    import threading

    sep_started_second = threading.Event()
    release_first_decode = threading.Event()

    class OverlapSeparator:
        using_gpu = True

        def __init__(self):
            self.calls = 0

        def separate(self, pcm):
            self.calls += 1
            if self.calls == 2:
                sep_started_second.set()
            return pcm

    class SlowFirstDecoder:
        def __init__(self):
            self.calls = 0

        def decode(self, pcm):
            self.calls += 1
            if self.calls == 1:
                assert sep_started_second.wait(2.0), "prep stage should prepare window 2 while window 1 decodes"
                release_first_decode.set()
            return f"line-{self.calls}"

    # Two 1-second chunks in offline music-vocal mode so prep & decode run concurrently.
    frame = np.full(320, 4000, dtype="<i2").tobytes()
    stream = [frame] * 100
    captions = []
    settings = Settings(mode="chunk", chunk_seconds=1.0, vad_profile=MUSIC_VOCAL_VAD)
    pipe = LivePipeline(settings, SlowFirstDecoder(), captions.append, realtime=False, separator=OverlapSeparator())
    pipe.run(iter(stream))

    assert release_first_decode.is_set()
    assert [c.text for c in captions] == ["line-1", "line-2"]
    assert [c.id for c in captions] == [1, 2]
    assert all(c.final for c in captions)


def test_live_pipeline_propagates_separator_failure_cleanly():
    class FailingSeparator:
        using_gpu = True

        def separate(self, pcm):
            raise RuntimeError("separator failed")

    class DummyDecoder:
        def decode(self, pcm):
            return "unused"

    frame = np.full(320, 4000, dtype="<i2").tobytes()
    errors = []
    settings = Settings(mode="chunk", chunk_seconds=1.0, vad_profile=MUSIC_VOCAL_VAD)
    pipe = LivePipeline(
        settings, DummyDecoder(), lambda _: None, on_error=errors.append, realtime=False, separator=FailingSeparator()
    )
    with pytest.raises(RuntimeError, match="separator failed"):
        pipe.run(iter([frame] * 60))
    assert pipe.stop.is_set()
    assert errors == ["separator failed"]


def test_recognizer_routes_shared_worker_vocal_separation(tmp_path, monkeypatch):
    import base64
    import json
    import queue

    from koeha.models.catalog import by_id
    from koeha.recognition.recognizer import Recognizer, WorkerVocalSeparator

    raw_pcm = b"\x10\x00" * 1600
    clean_pcm = b"\x20\x00" * 1600
    captured_env = {}
    requests = []

    class FakeWorker:
        def __init__(self):
            self.lines = queue.Queue()
            self.lines.put(json.dumps({"ready": True, "device": "cuda", "vocal_gpu": True}) + "\n")
            self.stdin = self
            self.stdout = iter(self.lines.get, None)

        def write(self, line):
            req = json.loads(line)
            requests.append(req)
            if req.get("op") == "separate":
                self.lines.put(json.dumps({"pcm": base64.b64encode(clean_pcm).decode("ascii")}) + "\n")
            else:
                self.lines.put(json.dumps({"text": "テスト", "seconds": 0.05}) + "\n")

        def flush(self):
            pass

        def poll(self):
            return 0

    fake = FakeWorker()

    def fake_popen(cmd, **kwargs):
        captured_env.update(kwargs.get("env") or {})
        return fake

    kim_path = tmp_path / "Kim_Vocal_2.onnx"
    kim_path.write_bytes(b"fake-onnx")
    monkeypatch.setattr("koeha.recognition.recognizer.is_ready", lambda *_: True)
    monkeypatch.setattr("koeha.recognition.recognizer.external_popen", fake_popen)

    decoder = Recognizer(tmp_path, by_id("whisper-large-v3"), "ja", vocal_model=kim_path)
    try:
        assert captured_env["KOEHA_VOCAL_MODEL"] == str(kim_path)
        assert decoder.has_worker_vocal is True
        sep = WorkerVocalSeparator(decoder)
        assert sep.using_gpu is True
        assert sep.separate(raw_pcm) == clean_pcm
        assert decoder.decode(clean_pcm) == "テスト"
    finally:
        decoder.close()
        fake.lines.put(None)

    assert requests[0]["op"] == "separate"
    assert "op" not in requests[1]


def test_recognizer_forwards_worker_status_updates_before_ready(tmp_path, monkeypatch):
    import json
    import queue

    from koeha.models.catalog import by_id
    from koeha.recognition.recognizer import Recognizer

    class FakeWorker:
        def __init__(self):
            self.lines = queue.Queue()
            self.lines.put(json.dumps({"status": "Loading vocal separator (Kim Vocal 2)"}) + "\n")
            self.lines.put(json.dumps({"ready": True, "device": "cuda", "vocal_gpu": True}) + "\n")
            self.stdin = self
            self.stdout = iter(self.lines.get, None)

        def write(self, line):
            pass

        def flush(self):
            pass

        def poll(self):
            return 0

    fake = FakeWorker()
    statuses = []
    kim_path = tmp_path / "Kim_Vocal_2.onnx"
    kim_path.write_bytes(b"fake-onnx")
    monkeypatch.setattr("koeha.recognition.recognizer.is_ready", lambda *_: True)
    monkeypatch.setattr("koeha.recognition.recognizer.external_popen", lambda *_, **__: fake)

    decoder = Recognizer(
        tmp_path, by_id("cohere-transcribe-2"), "ja", status=statuses.append, vocal_model=kim_path
    )
    try:
        assert decoder.has_worker_vocal is True
        assert statuses == ["Loading recognition model", "Loading vocal separator (Kim Vocal 2)"]
    finally:
        decoder.close()
        fake.lines.put(None)


def test_worker_vocal_separator_falls_back_to_eq_while_worker_warms_up(tmp_path, monkeypatch):
    import json
    import queue

    from koeha.models.catalog import by_id
    from koeha.recognition.recognizer import Recognizer, WorkerVocalSeparator

    t = np.arange(1600, dtype=np.float32) / 16000.0
    raw_pcm = np.rint(6000 * np.sin(2 * np.pi * 600 * t)).astype("<i2").tobytes()

    class FakeWorker:
        def __init__(self):
            self.lines = queue.Queue()
            self.lines.put(json.dumps({"ready": True, "device": "cuda", "vocal_gpu": True}) + "\n")
            self.stdin = self
            self.stdout = iter(self.lines.get, None)

        def write(self, line):
            req = json.loads(line)
            if req.get("op") == "separate":
                self.lines.put(json.dumps({"bypass": True, "unavailable": False}) + "\n")

        def flush(self):
            pass

        def poll(self):
            return 0

    fake = FakeWorker()
    kim_path = tmp_path / "Kim_Vocal_2.onnx"
    kim_path.write_bytes(b"fake-onnx")
    monkeypatch.setattr("koeha.recognition.recognizer.is_ready", lambda *_: True)
    monkeypatch.setattr("koeha.recognition.recognizer.external_popen", lambda *_, **__: fake)

    decoder = Recognizer(tmp_path, by_id("cohere-transcribe-2"), "ja", vocal_model=kim_path)
    try:
        sep = WorkerVocalSeparator(decoder)
        assert sep.separate(raw_pcm) == filter_vocal_band(raw_pcm)
    finally:
        decoder.close()
        fake.lines.put(None)


def test_cuda_vocal_onnx_graph_parser_reads_nodes_weights_and_last_use(tmp_path):
    from koeha.audio.vocal_cuda import load_onnx_graph

    def varint(v: int) -> bytes:
        out = bytearray()
        while True:
            b = v & 0x7F
            v >>= 7
            if v:
                out.append(b | 0x80)
            else:
                out.append(b)
                return bytes(out)

    def fld_len(num: int, data: bytes) -> bytes:
        return varint((num << 3) | 2) + varint(len(data)) + data

    def fld_int(num: int, val: int) -> bytes:
        return varint((num << 3) | 0) + varint(val)

    # Minimal valid ONNX ModelProto: Relu(input) -> Add(h1, bias) -> output
    bias = np.array([1.5, -0.5], dtype="<f4")
    tensor = fld_int(1, 2) + fld_int(2, 1) + fld_len(8, b"bias") + fld_len(9, bias.tobytes())
    node1 = fld_len(1, b"input") + fld_len(2, b"h1") + fld_len(4, b"Relu")
    node2 = fld_len(1, b"h1") + fld_len(1, b"bias") + fld_len(2, b"output") + fld_len(4, b"Add")
    in_vi = fld_len(1, b"input")
    out_vi = fld_len(1, b"output")
    graph = fld_len(1, node1) + fld_len(1, node2) + fld_len(5, tensor) + fld_len(11, in_vi) + fld_len(12, out_vi)
    model_path = tmp_path / "mini.onnx"
    model_path.write_bytes(fld_len(7, graph))

    nodes, weights, last_use, inp, out = load_onnx_graph(model_path)
    assert (inp, out) == ("input", "output")
    assert [op for op, *_ in nodes] == ["Relu", "Add"]
    np.testing.assert_allclose(weights["bias"], bias)
    assert last_use == {"input": 0, "h1": 1}


def test_kim_vocal_cache_checks_bytes_even_when_size_and_timestamp_match(tmp_path, monkeypatch):
    content = b"verified-onnx-data"
    monkeypatch.setattr(vocal, "KIM_VOCAL_2_SHA256", hashlib.sha256(content).hexdigest())
    requests = []

    def respond(request):
        requests.append(request.url)
        return httpx.Response(200, content=content)

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        monkeypatch.setattr(httpx, "stream", client.stream)
        path = vocal.ensure_kim_vocal_2(tmp_path)
        assert path == vocal.kim_vocal_2_path(tmp_path)
        assert vocal.ensure_kim_vocal_2(tmp_path) == path
        assert len(requests) == 1

        original = path.stat()
        path.write_bytes(b"X" + content[1:])
        os.utime(path, ns=(original.st_atime_ns, original.st_mtime_ns))
        assert vocal.ensure_kim_vocal_2(tmp_path).read_bytes() == content
        assert len(requests) == 2

        path.write_bytes(b"truncated")
        assert vocal.ensure_kim_vocal_2(tmp_path).read_bytes() == content
        assert len(requests) == 3

        with pytest.raises(InterruptedError):
            vocal.ensure_kim_vocal_2(tmp_path, cancel=lambda: True)
        assert len(requests) == 3


def test_cuda_vocal_separator_preloaded_graph_and_channels_last_accuracy(tmp_path):
    torch = pytest.importorskip("torch")
    from koeha.audio.vocal_cuda import CudaVocalSeparator

    rng = np.random.default_rng(42)
    conv_w = rng.normal(0, 0.2, size=(8, 4, 3, 3)).astype(np.float32)
    conv_b = rng.normal(0, 0.1, size=(8,)).astype(np.float32)
    bn_scale = np.ones((8,), dtype=np.float32)
    bn_bias = np.zeros((8,), dtype=np.float32)
    bn_mean = np.zeros((8,), dtype=np.float32)
    bn_var = np.ones((8,), dtype=np.float32)
    proj = rng.normal(0, 0.2, size=(16, 16)).astype(np.float32)
    convt_w = rng.normal(0, 0.2, size=(8, 4, 2, 2)).astype(np.float32)

    nodes = [
        ("Conv", ("x", "conv_w", "conv_b"), ("c1",), {"pads": (1, 1, 1, 1), "strides": (2, 2)}),
        ("BatchNormalization", ("c1", "bn_s", "bn_b", "bn_m", "bn_v"), ("b1",), {"epsilon": 1e-5}),
        ("Relu", ("b1",), ("r1",), {}),
        ("Transpose", ("r1",), ("t1",), {"perm": (0, 1, 3, 2)}),
        ("MatMul", ("t1", "proj"), ("m1",), {}),
        ("Transpose", ("m1",), ("t2",), {"perm": (0, 1, 3, 2)}),
        ("ConvTranspose", ("t2", "convt_w"), ("y",), {"strides": (2, 2), "pads": (0, 0, 0, 0)}),
    ]
    weights = {
        "conv_w": conv_w, "conv_b": conv_b,
        "bn_s": bn_scale, "bn_b": bn_bias, "bn_m": bn_mean, "bn_v": bn_var,
        "proj": proj, "convt_w": convt_w,
    }
    last_use = {"x": 0, "c1": 1, "b1": 2, "r1": 3, "t1": 4, "m1": 5, "t2": 6}
    graph = (nodes, weights, last_use, "x", "y")

    sample = rng.normal(0, 0.5, size=(1, 4, 32, 16)).astype(np.float32)
    cpu_sep = CudaVocalSeparator(tmp_path / "unused.onnx", device="cpu", preloaded_graph=graph)
    cpu_out = cpu_sep._run_chunk(sample)
    assert cpu_out.shape == sample.shape
    assert cpu_out.flags["C_CONTIGUOUS"]

    if torch.cuda.is_available():
        prev_bench = torch.backends.cudnn.benchmark
        torch.backends.cudnn.benchmark = True
        try:
            gpu_sep = CudaVocalSeparator(tmp_path / "unused.onnx", device="cuda", preloaded_graph=graph)
            assert gpu_sep.weights["conv_w"].is_contiguous(memory_format=torch.channels_last)
            assert gpu_sep.weights["convt_w"].is_contiguous(memory_format=torch.channels_last)
            gpu_out = gpu_sep._run_chunk(sample)
            assert torch.backends.cudnn.benchmark is True
        finally:
            torch.backends.cudnn.benchmark = prev_bench
        assert gpu_out.shape == sample.shape
        assert gpu_out.flags["C_CONTIGUOUS"]
        np.testing.assert_allclose(gpu_out, cpu_out, atol=1e-2, rtol=2e-2)
