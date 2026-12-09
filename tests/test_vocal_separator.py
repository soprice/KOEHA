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
