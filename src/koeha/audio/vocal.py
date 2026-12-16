"""Realtime vocal separation using UVR MDX-Net (Kim Vocal 2) via ONNX Runtime."""
import json
import os
from pathlib import Path

import httpx
import numpy as np
import onnxruntime as ort

from koeha.audio.capture import RATE
from koeha.audio.vocal_dsp import (
    _HANN_WINDOW,
    EDGE_FADE_SECONDS,
    MDX_COMPENSATE,
    MDX_DIM_F,
    MDX_DIM_T,
    MDX_HOP,
    MDX_LOW_CUT_BINS,
    MDX_N_FFT,
    MDX_RATE,
    VOCAL_DRY_MIX,
    VOCAL_WET_MIX,
    _istft,
    _next_smooth_multiple,
    _resample,
    _stft,
    separate_pcm,
    separate_spectrogram,
)
from koeha.models.catalog import download

__all__ = [
    "EDGE_FADE_SECONDS",
    "KIM_VOCAL_2_RELPATH",
    "KIM_VOCAL_2_SHA256",
    "KIM_VOCAL_2_URL",
    "MDX_COMPENSATE",
    "MDX_DIM_F",
    "MDX_DIM_T",
    "MDX_HOP",
    "MDX_LOW_CUT_BINS",
    "MDX_N_FFT",
    "MDX_RATE",
    "VOCAL_DRY_MIX",
    "VOCAL_WET_MIX",
    "VocalSeparator",
    "_HANN_WINDOW",
    "_istft",
    "_next_smooth_multiple",
    "_resample",
    "_stft",
    "ensure_kim_vocal_2",
    "kim_vocal_2_path",
    "load_music_separator",
]

KIM_VOCAL_2_URL = (
    "https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/Kim_Vocal_2.onnx"
)
KIM_VOCAL_2_SHA256 = "ce74ef3b6a6024ce44211a07be9cf8bc6d87728cc852a68ab34eb8e58cde9c8b"
KIM_VOCAL_2_RELPATH = Path("vocal") / "Kim_Vocal_2.onnx"


def kim_vocal_2_path(root: Path) -> Path:
    return Path(root) / KIM_VOCAL_2_RELPATH


def _kim_vocal_2_receipt(target: Path) -> Path:
    return target.with_name(target.name + ".verified.json")


def _has_verified_receipt(target: Path) -> bool:
    if not target.is_file():
        return False
    try:
        record = json.loads(_kim_vocal_2_receipt(target).read_text(encoding="utf-8"))
        return (
            isinstance(record, dict)
            and record.get("sha256") == KIM_VOCAL_2_SHA256
            and record.get("size") == target.stat().st_size
        )
    except (OSError, ValueError):
        return False


def _write_verified_receipt(target: Path) -> None:
    try:
        receipt = _kim_vocal_2_receipt(target)
        partial = receipt.with_suffix(".tmp")
        partial.write_text(
            json.dumps({"sha256": KIM_VOCAL_2_SHA256, "size": target.stat().st_size}),
            encoding="utf-8",
        )
        os.replace(partial, receipt)
    except OSError:
        pass


def ensure_kim_vocal_2(root: Path, report=None, cancel=lambda: False) -> Path:
    """Download and SHA256-verify Kim_Vocal_2.onnx if not already cached and verified locally."""
    target = kim_vocal_2_path(root)
    if _has_verified_receipt(target):
        return target
    if report is None:
        download(KIM_VOCAL_2_URL, target, KIM_VOCAL_2_SHA256, cancel=cancel, label="Kim Vocal 2")
    else:
        download(KIM_VOCAL_2_URL, target, KIM_VOCAL_2_SHA256, report, cancel, label="Kim Vocal 2")
    if target.is_file():
        _write_verified_receipt(target)
    return target


def _select_providers() -> list[str]:
    available = ort.get_available_providers()
    preferred = ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider")
    selected = [provider for provider in preferred if provider in available]
    return selected or ["CPUExecutionProvider"]


class VocalSeparator:
    """Isolate singing vocals from background music with Kim Vocal 2 (MDX-Net ONNX)."""

    def __init__(self, model_path: Path | str):
        options = ort.SessionOptions()
        threads = min(4, max(1, os.cpu_count() or 1))
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        providers = _select_providers()
        self.session = ort.InferenceSession(str(model_path), options, providers=providers)
        active = self.session.get_providers()
        self.using_gpu = any(p in active for p in ("CUDAExecutionProvider", "DmlExecutionProvider"))
        self.input_name = self.session.get_inputs()[0].name

    def warmup(self) -> None:
        """Compile GPU shaders ahead of live capture so the first chunk has no cold stall."""
        if self.using_gpu:
            self._run_chunk(np.zeros((1, 4, MDX_DIM_F, MDX_DIM_T), dtype=np.float32))

    def _run_chunk(self, chunk_4ch: np.ndarray) -> np.ndarray:
        """Run one [1, 4, 3072, 256] spectrogram chunk through the ONNX session."""
        return self.session.run(None, {self.input_name: chunk_4ch})[0]

    def _separate_spec(self, spec: np.ndarray) -> np.ndarray:
        """Separate a mono complex spectrogram [dim_f, n_frames] via stereo-duplicated MDX-Net."""
        return separate_spectrogram(spec, self._run_chunk)

    def separate(self, pcm: bytes, rate: int = RATE) -> bytes:
        """Extract vocals from 16-bit mono PCM bytes and return 16-bit mono PCM at the same rate."""
        return separate_pcm(pcm, self._run_chunk, rate=rate)


def load_music_separator(root: Path, status=lambda _: None, cancel=lambda: False) -> VocalSeparator | None:
    """Ensure Kim Vocal 2 is cached and load it; fall back to None if offline or unavailable."""
    target = kim_vocal_2_path(root)
    try:
        if not target.is_file():
            status("Downloading vocal separator (Kim Vocal 2)")
        path = ensure_kim_vocal_2(root, cancel=cancel)
        if cancel():
            raise InterruptedError("Vocal separator loading cancelled")
        status("Loading vocal separator (Kim Vocal 2)")
        separator = VocalSeparator(path)
        separator.warmup()
        return separator
    except InterruptedError:
        raise
    except (httpx.HTTPError, OSError, RuntimeError):
        return None

