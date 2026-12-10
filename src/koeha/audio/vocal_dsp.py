"""Pure-NumPy MDX-Net DSP helpers shared by ONNX Runtime and PyTorch CUDA vocal separators."""
import math
from collections.abc import Callable

import numpy as np

RATE = 16000
MDX_RATE = 44100
MDX_N_FFT = 7680
MDX_HOP = 1024
MDX_DIM_F = 3072
MDX_DIM_T = 256
MDX_COMPENSATE = 1.009
MDX_LOW_CUT_BINS = 3
# 80% separated vocal + 20% original preserves consonant onsets while suppressing accompaniment.
VOCAL_WET_MIX = 0.80
VOCAL_DRY_MIX = 1.0 - VOCAL_WET_MIX
EDGE_FADE_SECONDS = 0.010
_HANN_WINDOW = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(MDX_N_FFT, dtype=np.float32) / MDX_N_FFT)).astype(
    np.float32
)


def _next_smooth_multiple(n: int, step: int) -> int:
    """Smallest multiple of ``step`` >= ``n`` whose multiplier has only {2, 3, 5, 7} prime factors."""
    k = (n + step - 1) // step
    while True:
        m = k
        for prime in (2, 3, 5, 7):
            while m % prime == 0:
                m //= prime
        if m == 1:
            return k * step
        k += 1


def _resample(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Zero-phase bandlimited FFT resampling with smooth-length reflect padding to avoid prime-length slowdowns."""
    if src_rate == dst_rate or len(samples) < 2:
        return samples.astype(np.float32, copy=False)
    src_len = len(samples)
    dst_len = max(2, int(round(src_len * dst_rate / src_rate)))
    step = src_rate // math.gcd(src_rate, dst_rate)
    pad_src = _next_smooth_multiple(src_len, step)
    audio = samples.astype(np.float32, copy=False)
    if pad_src > src_len:
        pad_n = pad_src - src_len
        audio = np.pad(audio, (0, pad_n), mode="reflect" if src_len > pad_n else "edge")
    pad_dst = pad_src * dst_rate // src_rate
    spec = np.fft.rfft(audio)
    dst_bins = pad_dst // 2 + 1
    resized = np.zeros(dst_bins, dtype=spec.dtype)
    copy_bins = min(len(spec), dst_bins)
    resized[:copy_bins] = spec[:copy_bins]
    out = np.fft.irfft(resized, n=pad_dst) * (pad_dst / pad_src)
    return out[:dst_len].astype(np.float32, copy=False)


def _stft(samples: np.ndarray) -> np.ndarray:
    """Centered periodic-Hann STFT matching torch.stft(..., center=True, onesided=True)."""
    pad = MDX_N_FFT // 2
    mode = "reflect" if len(samples) > pad else "constant"
    padded = np.pad(samples, (pad, pad), mode=mode)
    n_frames = 1 + (len(padded) - MDX_N_FFT) // MDX_HOP
    strides = (padded.strides[0] * MDX_HOP, padded.strides[0])
    frames = np.lib.stride_tricks.as_strided(padded, shape=(n_frames, MDX_N_FFT), strides=strides)
    spec = np.fft.rfft(frames * _HANN_WINDOW, axis=1)
    return spec.T.astype(np.complex64, copy=False)


def _istft(spec: np.ndarray, target_len: int) -> np.ndarray:
    """COLA-normalized inverse STFT matching torch.istft(..., center=True)."""
    n_frames = spec.shape[1]
    full_bins = MDX_N_FFT // 2 + 1
    full_spec = np.zeros((full_bins, n_frames), dtype=np.complex64)
    copy_bins = min(spec.shape[0], full_bins)
    full_spec[:copy_bins, :] = spec[:copy_bins, :]
    full_spec[:MDX_LOW_CUT_BINS, :] = 0.0
    frames = np.fft.irfft(full_spec.T, n=MDX_N_FFT, axis=1).astype(np.float32, copy=False)
    out_len = MDX_N_FFT + MDX_HOP * (n_frames - 1)
    output = np.zeros(out_len, dtype=np.float32)
    window_sum = np.zeros(out_len, dtype=np.float32)
    win_sq = _HANN_WINDOW * _HANN_WINDOW
    for idx in range(n_frames):
        pos = idx * MDX_HOP
        output[pos:pos + MDX_N_FFT] += frames[idx] * _HANN_WINDOW
        window_sum[pos:pos + MDX_N_FFT] += win_sq
    valid = window_sum > 1e-8
    output[valid] /= window_sum[valid]
    pad = MDX_N_FFT // 2
    return output[pad:pad + target_len]


def separate_spectrogram(spec: np.ndarray, run_chunk: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """Separate a mono complex spectrogram [dim_f, n_frames] via stereo-duplicated MDX-Net."""
    cropped = spec[:MDX_DIM_F, :]
    n_frames = cropped.shape[1]
    re = cropped.real.astype(np.float32, copy=False)
    im = cropped.imag.astype(np.float32, copy=False)
    stacked = np.stack((re, im, re, im), axis=0)  # [4, dim_f, n_frames]

    if n_frames <= MDX_DIM_T:
        buf = np.zeros((1, 4, MDX_DIM_F, MDX_DIM_T), dtype=np.float32)
        buf[0, :, :, :n_frames] = stacked
        out = run_chunk(buf)[0, :, :, :n_frames]
    else:
        step = MDX_DIM_T // 2
        accum = np.zeros((4, MDX_DIM_F, n_frames), dtype=np.float32)
        weights = np.zeros((1, 1, n_frames), dtype=np.float32)
        # Hann half-cosine crossfade across overlapping chunks prevents boundary clicks/pops.
        fade_in = 0.5 * (1.0 - np.cos(np.pi * np.arange(step, dtype=np.float32) / max(step - 1, 1)))
        fade_out = fade_in[::-1]
        start = 0
        while start < n_frames:
            end = min(start + MDX_DIM_T, n_frames)
            width = end - start
            buf = np.zeros((1, 4, MDX_DIM_F, MDX_DIM_T), dtype=np.float32)
            buf[0, :, :, :width] = stacked[:, :, start:end]
            pred = run_chunk(buf)[0, :, :, :width]
            w = np.ones(width, dtype=np.float32)
            if start > 0:
                left = min(step, width)
                w[:left] = fade_in[:left]
            if end < n_frames:
                right = min(step, width)
                w[-right:] = np.minimum(w[-right:], fade_out[-right:])
            accum[:, :, start:end] += pred * w[None, None, :]
            weights[:, :, start:end] += w[None, None, :]
            if end == n_frames:
                break
            start += step
        out = accum / np.maximum(weights, 1e-8)

    # Average separated left and right vocal channels back to mono complex spectrogram.
    vocal_re = 0.5 * (out[0] + out[2])
    vocal_im = 0.5 * (out[1] + out[3])
    return vocal_re + 1j * vocal_im


def separate_pcm(pcm: bytes, run_chunk: Callable[[np.ndarray], np.ndarray], rate: int = RATE) -> bytes:
    """Extract vocals from 16-bit mono PCM bytes and return 16-bit mono PCM at the same rate."""
    if len(pcm) < 4:
        return pcm
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    if np.all(samples == samples[0]):
        return pcm
    audio_44k = _resample(samples, rate, MDX_RATE)
    spec = _stft(audio_44k)
    vocal_spec = separate_spectrogram(spec, run_chunk)
    vocal_44k = _istft(vocal_spec, len(audio_44k)) * MDX_COMPENSATE
    vocal_out = _resample(vocal_44k, MDX_RATE, rate)
    if len(vocal_out) != len(samples):
        resized = np.zeros(len(samples), dtype=np.float32)
        copy_len = min(len(vocal_out), len(samples))
        resized[:copy_len] = vocal_out[:copy_len]
        vocal_out = resized
    # Taper the wet component over 10 ms at chunk edges to eliminate click/pop transients.
    edge = min(int(EDGE_FADE_SECONDS * rate), len(samples) // 8)
    if edge > 1:
        taper = 0.5 * (1.0 - np.cos(np.pi * np.arange(edge, dtype=np.float32) / (edge - 1)))
        vocal_out = vocal_out.copy()
        vocal_out[:edge] *= taper
        vocal_out[-edge:] *= taper[::-1]
    mixed = VOCAL_WET_MIX * vocal_out + VOCAL_DRY_MIX * samples
    return np.clip(np.rint(mixed * 32768.0), -32768.0, 32767.0).astype("<i2").tobytes()
