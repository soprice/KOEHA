"""Benchmark Qwen3-ASR vs Cohere Transcribe 2 on identical KOEHA segmentation chunks.

Run inside the isolated Cohere test environment:
    .venv-cohere\\Scripts\\python.exe scripts\\bench_asr_compare.py --smoke-test
    .venv-cohere\\Scripts\\python.exe scripts\\bench_asr_compare.py --audio song.wav --lyrics lyrics.txt
    .venv-cohere\\Scripts\\python.exe scripts\\bench_asr_compare.py --chunks-dir chunks/ --lyrics lyrics.txt
"""
import argparse
import re
import sys
import time
import wave
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from koeha.audio.capture import RATE, file_audio, frames  # noqa: E402
from koeha.audio.pipeline import filter_vocal_band  # noqa: E402
from koeha.audio.segmentation import Segmenter  # noqa: E402
from koeha.audio.vad import VoiceDetector  # noqa: E402
from koeha.audio.vocal import load_music_separator  # noqa: E402
from koeha.core.paths import data_root  # noqa: E402
from koeha.core.settings import MUSIC_VOCAL_VAD, SPEECH_VAD, Settings  # noqa: E402
from koeha.models.catalog import by_id  # noqa: E402
from koeha.recognition.recognizer import Recognizer  # noqa: E402
from koeha.recognition.worker import (  # noqa: E402
    clean_music_hallucinations,
    load_cohere_crispasr,
    transcribe_cohere_transcribe,
)

_PUNCT_SPACE_RE = re.compile(
    r"[\s\u3000.,!?;:'\"()\[\]{}<>「」『』（）【】［］《》｜|、。！？…\-—~～・♪♫♬♩🎵🎶]+"
)
_SECTION_HEADER_RE = re.compile(r"^\s*\[.*\]\s*$")


def normalize_strict(text: str) -> str:
    """Remove whitespace and punctuation for strict character accuracy."""
    return _PUNCT_SPACE_RE.sub("", text).strip()


def to_hiragana(text: str) -> str:
    """Convert Japanese text to hiragana reading via pykakasi, stripping punctuation/spaces."""
    import pykakasi

    kks = pykakasi.kakasi()
    joined = "".join(item["hira"] for item in kks.convert(normalize_strict(text)))
    return normalize_strict(joined)


def load_reference_lyrics(path: Path) -> str:
    """Read reference lyrics text, dropping section headers like [Verse 1] / [Chorus]."""
    lines = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not _SECTION_HEADER_RE.match(line)
    ]
    return "\n".join(lines)


def char_accuracy(reference: str, hypothesis: str) -> float:
    """Return 1 - CER (clamped to [0, 1]) comparing characters with jiwer."""
    from jiwer import cer

    if not reference:
        return 1.0 if not hypothesis else 0.0
    # Space-separate characters so jiwer treats every character uniformly across Japanese/Latin.
    ref_chars = " ".join(reference)
    hyp_chars = " ".join(hypothesis)
    return max(0.0, 1.0 - cer(ref_chars, hyp_chars))


def read_wav_pcm16(path: Path) -> bytes:
    with wave.open(str(path), "rb") as stream:
        if stream.getframerate() != RATE or stream.getnchannels() != 1 or stream.getsampwidth() != 2:
            raise ValueError(f"Chunk WAV must be 16kHz 16-bit mono PCM: {path}")
        return stream.readframes(stream.getnframes())


def segment_audio_file(audio_path: Path, *, vad_profile: str, use_vocal_sep: bool,
                       save_chunks: Path | None = None) -> list[bytes]:
    """Run KOEHA's exact VAD + Segmenter (+ optional Kim Vocal 2) to produce final PCM chunks."""
    root = data_root()
    settings = Settings(mode="sentence", vad_profile=vad_profile, language="ja")
    vad_path = root / "vad" / "silero.onnx"
    detector = VoiceDetector(vad_path, settings.speech_confidence, profile=vad_profile) if vad_path.is_file() else None
    segmenter = Segmenter(settings, detector, quiet_boundaries=True)
    separator = load_music_separator(root, status=print) if (vad_profile == MUSIC_VOCAL_VAD and use_vocal_sep) else None

    finals = []
    for frame in frames(file_audio(audio_path)):
        for window in segmenter.push(frame):
            if window.final:
                finals.append(window)
    finals.extend(segmenter.flush())

    chunks = []
    if save_chunks is not None:
        save_chunks.mkdir(parents=True, exist_ok=True)
    for idx, window in enumerate(finals, 1):
        if vad_profile == MUSIC_VOCAL_VAD:
            pcm = separator.separate(window.pcm) if separator is not None else filter_vocal_band(window.pcm)
        else:
            pcm = window.pcm
        chunks.append(pcm)
        if save_chunks is not None:
            out_wav = save_chunks / f"chunk_{idx:03d}.wav"
            with wave.open(str(out_wav), "wb") as stream:
                stream.setnchannels(1)
                stream.setsampwidth(2)
                stream.setframerate(RATE)
                stream.writeframes(pcm)
    return chunks


def load_cohere_direct(model_repo: str):
    """Load Cohere Transcribe 2 directly via transformers (bfloat16 + SDPA on CUDA)."""
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"[cohere] Loading {model_repo} on {device} ({dtype}, sdpa)...", flush=True)
    processor = AutoProcessor.from_pretrained(model_repo)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_repo, dtype=dtype, attn_implementation="sdpa"
    ).to(device).eval()
    # Warm up CUDA kernels on a short non-silent tone so chunk #1 latency isn't skewed.
    if device == "cuda":
        warmup = np.full(RATE // 2, 0.01, dtype=np.float32)
        with torch.inference_mode():
            transcribe_cohere_transcribe(model, processor, warmup, "ja", device, max_new_tokens=8)
    return model, processor, device


def smoke_test_cohere(model, processor, device, *, language="ja", sample_wav: Path | None = None):
    """Verify 1s silence does not crash or hallucinate, and optional sample WAV transcribes."""
    import torch

    silence = np.zeros(RATE, dtype=np.float32)
    began = time.perf_counter()
    with torch.inference_mode():
        text = transcribe_cohere_transcribe(model, processor, silence, language, device, transcript_mode="verbatim")
    elapsed_ms = (time.perf_counter() - began) * 1000.0
    print(f"[smoke] 1s silence -> {text!r} ({elapsed_ms:.1f} ms)", flush=True)
    if text:
        print(f"[smoke] WARNING: non-empty output on 1s silence: {text!r}", flush=True)

    if sample_wav is not None and sample_wav.is_file():
        pcm = b"".join(frames(file_audio(sample_wav)))
        audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        for mode in ("verbatim", "clean"):
            began = time.perf_counter()
            with torch.inference_mode():
                sample_text = transcribe_cohere_transcribe(
                    model, processor, audio, language, device, transcript_mode=mode
                )
            ms = (time.perf_counter() - began) * 1000.0
            print(f"[smoke] sample ({mode}) -> {sample_text!r} ({ms:.1f} ms)", flush=True)


def run_cohere_benchmark(model, processor, device, chunks: list[bytes], *, language: str, transcript_mode: str):
    import torch

    texts = []
    latencies_ms = []
    for pcm in chunks:
        audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        began = time.perf_counter()
        with torch.inference_mode():
            text = transcribe_cohere_transcribe(
                model, processor, audio, language, device, transcript_mode=transcript_mode
            )
        latencies_ms.append((time.perf_counter() - began) * 1000.0)
        texts.append(text)
    return texts, latencies_ms


def run_qwen_benchmark(chunks: list[bytes], *, language: str):
    root = data_root()
    decoder = Recognizer(root, by_id("qwen3-asr"), language, status=print)
    texts = []
    latencies_ms = []
    try:
        for pcm in chunks:
            began = time.perf_counter()
            text = clean_music_hallucinations(decoder.decode(pcm))
            latencies_ms.append((time.perf_counter() - began) * 1000.0)
            texts.append(text)
    finally:
        decoder.close()
    return texts, latencies_ms


def run_crispasr_benchmark(gguf_path: Path, chunks: list[bytes], *, language: str):
    print(f"[crispasr] Loading {gguf_path.name} (CUDA + lossless cohere_v2 optimizations)...", flush=True)
    session = load_cohere_crispasr(gguf_path, "cuda")
    texts = []
    latencies_ms = []
    try:
        # Warm up CUDA kernels and cached decoder graph on a faint non-zero tone first.
        _ = session.transcribe(np.full(RATE // 2, 1e-3, dtype=np.float32), sample_rate=RATE, language=language)
        silence = np.zeros(RATE, dtype=np.float32)
        began = time.perf_counter()
        sil_segs = session.transcribe(silence, sample_rate=RATE, language=language)
        sil_text = clean_music_hallucinations("".join(seg.text for seg in sil_segs))
        print(f"[crispasr-smoke] 1s silence -> {sil_text!r} ({(time.perf_counter() - began) * 1000.0:.1f} ms)", flush=True)
        for pcm in chunks:
            audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
            began = time.perf_counter()
            segs = session.transcribe(audio, sample_rate=RATE, language=language)
            raw = "".join(seg.text for seg in segs)
            text = clean_music_hallucinations(raw)
            latencies_ms.append((time.perf_counter() - began) * 1000.0)
            texts.append(text)
    finally:
        session.close()
    return texts, latencies_ms


def print_summary(rows: list[tuple[str, float, float, float]]):
    header = f"{'Model / Mode':<42} | {'Strict Char Acc':>15} | {'Kana Acc':>10} | {'Avg Latency':>12}"
    print("\n" + header)
    print("-" * len(header))
    for name, strict_acc, kana_acc, avg_ms in rows:
        print(f"{name:<42} | {strict_acc * 100:>14.2f}% | {kana_acc * 100:>9.2f}% | {avg_ms:>9.1f} ms")


def main():
    parser = argparse.ArgumentParser(description="Benchmark Qwen3-ASR vs Cohere Transcribe 2 on KOEHA chunks.")
    parser.add_argument("--audio", type=Path, help="Input song/audio file to segment with KOEHA.")
    parser.add_argument("--chunks-dir", type=Path, help="Directory of pre-segmented 16kHz mono chunk_*.wav files.")
    parser.add_argument("--save-chunks", type=Path, help="Optionally save segmented chunks as WAV files.")
    parser.add_argument("--lyrics", type=Path, help="Reference lyrics .txt file.")
    parser.add_argument("--language", default="ja")
    parser.add_argument("--vad-profile", choices=(MUSIC_VOCAL_VAD, SPEECH_VAD), default=MUSIC_VOCAL_VAD)
    parser.add_argument("--no-vocal-sep", action="store_true", help="Use Bandpass EQ instead of Kim Vocal 2.")
    parser.add_argument("--cohere-model", default="CohereLabs/cohere-transcribe-2.0",
                        help="Cohere model repo (2.0 or 2.0-nano).")
    parser.add_argument("--crispasr-gguf", type=Path, help="Optional GGUF path to benchmark via CrispASR CUDA.")
    parser.add_argument("--skip-qwen", action="store_true", help="Skip Qwen3-ASR benchmark.")
    parser.add_argument("--skip-hf-cohere", action="store_true", help="Skip PyTorch/transformers Cohere benchmark.")
    parser.add_argument("--smoke-test", action="store_true", help="Run 1s silence + optional sample WAV smoke test.")
    parser.add_argument("--sample-wav", type=Path, help="Optional short WAV for --smoke-test.")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    model = processor = device = None
    if not args.skip_hf_cohere:
        model, processor, device = load_cohere_direct(args.cohere_model)
        smoke_test_cohere(model, processor, device, language=args.language, sample_wav=args.sample_wav)
        if args.smoke_test and not args.audio and not args.chunks_dir:
            return 0

    if args.chunks_dir:
        wav_files = sorted(args.chunks_dir.glob("*.wav"))
        chunks = [read_wav_pcm16(path) for path in wav_files]
    elif args.audio:
        chunks = segment_audio_file(
            args.audio,
            vad_profile=args.vad_profile,
            use_vocal_sep=not args.no_vocal_sep,
            save_chunks=args.save_chunks,
        )
    else:
        parser.error("Provide --audio or --chunks-dir (or use --smoke-test).")

    if not chunks:
        print("No voiced chunks produced.", file=sys.stderr)
        return 1
    print(f"[bench] Evaluating {len(chunks)} chunks...", flush=True)

    reference = load_reference_lyrics(args.lyrics) if args.lyrics else ""
    ref_strict = normalize_strict(reference)
    ref_kana = to_hiragana(reference) if reference else ""

    results = []
    if not args.skip_qwen:
        try:
            q_texts, q_ms = run_qwen_benchmark(chunks, language=args.language)
            results.append(("Qwen3-ASR-1.7B", q_texts, q_ms))
        except Exception as error:
            print(f"[bench] Skipping Qwen3-ASR ({error})", flush=True)

    if not args.skip_hf_cohere:
        for mode in ("verbatim", "clean"):
            c_texts, c_ms = run_cohere_benchmark(model, processor, device, chunks, language=args.language, transcript_mode=mode)
            results.append((f"{args.cohere_model} ({mode})", c_texts, c_ms))

    if args.crispasr_gguf:
        g_texts, g_ms = run_crispasr_benchmark(args.crispasr_gguf, chunks, language=args.language)
        results.append((f"CrispASR ({args.crispasr_gguf.name})", g_texts, g_ms))

    summary_rows = []
    for label, texts, latencies in results:
        joined = "\n".join(t for t in texts if t)
        print(f"\n=== {label} ===")
        for idx, line in enumerate(texts, 1):
            print(f"  [{idx:02d}] {line}")
        avg_ms = sum(latencies) / len(latencies)
        if reference:
            strict_acc = char_accuracy(ref_strict, normalize_strict(joined))
            kana_acc = char_accuracy(ref_kana, to_hiragana(joined))
            summary_rows.append((label, strict_acc, kana_acc, avg_ms))
        else:
            summary_rows.append((label, 0.0, 0.0, avg_ms))

    if reference:
        print_summary(summary_rows)
    else:
        print("\n(Pass --lyrics <file.txt> to compute Strict Char Accuracy and Kana Accuracy.)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
