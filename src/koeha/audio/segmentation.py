"""Sample-clock segmentation with speculative previews and reliable final windows."""
from collections import deque
from itertools import groupby, takewhile
from typing import NamedTuple

import numpy as np

from koeha.audio.capture import RATE
from koeha.core.events import AudioWindow
from koeha.core.settings import MUSIC_VOCAL_VAD, Settings

OVERLAP_BYTES = int(0.3 * RATE * 2)  # 300 ms acoustic lead-in across forced window splits
MUSIC_OVERLAP_BYTES = int(0.14 * RATE * 2)  # 140 ms lead-in in music mode to avoid duplicating words
PREROLL_FRAMES = 20  # 400 ms ring of idle audio kept ahead of a vocal onset
PHRASE_CAP_SECONDS = 6.0  # keep live sentence windows compact so ASR decoding stays fast
MUSIC_PHRASE_CAP_SECONDS = 8.0  # allow longer singing phrases before forcing a split
QUIET_LOOKBACK = int(1.5 * RATE)
MUSIC_QUIET_LOOKBACK = int(2.0 * RATE)
QUIET_MIN_SAMPLES = int(0.08 * RATE)
MUSIC_QUIET_MIN_SAMPLES = int(0.14 * RATE)
MIN_VOICE_SAMPLES = int(0.2 * RATE)
MUSIC_MIN_VOICE_SAMPLES = int(0.45 * RATE)  # filter short intro/instrumental blips in music-vocal mode
MUSIC_BREATH_PROB_THRESHOLD = 0.20
BREATH_MIN_LENGTH_SECONDS = 3.2
MUSIC_BREATH_MIN_LENGTH_SECONDS = 3.2
BREATH_SILENCE_SECONDS = 0.32
MUSIC_BREATH_SILENCE_SECONDS = 0.42  # avoid splitting short vocal phrases in music mode


class BoundaryFrame(NamedTuple):
    start: int
    end: int
    level: float
    speaking: bool
    vocal_quiet: bool = False

    @property
    def samples(self):
        return self.end - self.start


class Segmenter:
    def __init__(self, settings: Settings, detector=None, *, quiet_boundaries=False):
        self.settings = settings
        self.music_vocal = settings.vad_profile == MUSIC_VOCAL_VAD
        self.min_voice_samples = MUSIC_MIN_VOICE_SAMPLES if self.music_vocal else MIN_VOICE_SAMPLES
        self.min_preview_samples = max(int(0.25 * RATE), self.min_voice_samples)
        self.quiet_boundaries = quiet_boundaries and settings.mode == "sentence"
        self.clock = 0.0
        # Keep an independent input sample count for PCM ownership audits.
        self.sample_clock = 0
        self.sequence = 0
        self.start = 0.0
        self.audio = bytearray()
        self.preroll = deque(maxlen=PREROLL_FRAMES)
        self.audible_run = 0  # trailing preroll frames at or above half the voice threshold
        self.carryover = b""
        self.voice_samples = 0
        self.silence = 0.0
        self.breath_silence = 0.0
        self.last_preview = 0.0
        self.preview_end_sample = 0
        self.boundary_frames: deque[BoundaryFrame] = deque()
        self.level = 0.0
        self.detector = detector

    def push(self, pcm: bytes) -> list[AudioWindow]:
        duration = len(pcm) / (RATE * 2)
        self.clock += duration
        frame_start = self.sample_clock
        self.sample_clock += len(pcm) // 2
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        self.level = float(np.sqrt(np.mean(samples * samples))) if len(samples) else 0.0
        voice_threshold = self.settings.vad_voice_threshold
        rms_gate = voice_threshold * (0.5 if self.audio else 1.0)
        speaking = self.level >= rms_gate
        raw_prob = None
        if self.detector is not None:
            speaking = self.detector(pcm) and speaking
            raw_prob = getattr(self.detector, "probability", None)
        if not self.audio:
            # Keep the latest idle audio unconditionally: a soft onset must survive one quiet frame,
            # such as a stop closure, between it and the first frame that counts as speech.
            self.preroll.append(pcm)
            audible = self.level >= voice_threshold * 0.5
            self.audible_run = min(self.audible_run + 1, PREROLL_FRAMES) if audible else 0
            if not speaking:
                self.carryover = b""
                return []
            self.sequence += 1
            # Carryover and quieter lead-in are acoustic context for the recognizer. The window is
            # still timed from its unbroken audible run, so split timing and captions do not move.
            timed = list(self.preroll)[-self.audible_run:]
            self.audio.extend(self.carryover)
            self.audio.extend(b"".join(self.preroll))
            self.start = max(0, self.clock - sum(len(p) for p in timed) / (RATE * 2))
            self.carryover = b""
            self.preroll.clear()
            self.audible_run = 0
            self.last_preview = self.clock
            if self.quiet_boundaries:
                self.preview_end_sample = round(self.start * RATE)
        else:
            self.audio.extend(pcm)
        if speaking:
            self.voice_samples += len(samples)
        self.silence = 0 if speaking else self.silence + duration
        # In music-vocal mode, measure breath pauses from raw Silero probability rather than
        # waiting for the ~704 ms vocal hangover to expire.
        vocal_quiet = not speaking or (
            self.music_vocal and raw_prob is not None and raw_prob < MUSIC_BREATH_PROB_THRESHOLD
        )
        if self.music_vocal and raw_prob is not None:
            self.breath_silence = self.breath_silence + duration if vocal_quiet else 0.0
        else:
            self.breath_silence = self.silence
        if self.quiet_boundaries:
            lookback = MUSIC_QUIET_LOOKBACK if self.music_vocal else QUIET_LOOKBACK
            self.boundary_frames.append(
                BoundaryFrame(frame_start, self.sample_clock, self.level, speaking, vocal_quiet)
            )
            while self.boundary_frames[0].end <= self.sample_clock - lookback:
                self.boundary_frames.popleft()
        length = self.clock - self.start
        phrase_cap = MUSIC_PHRASE_CAP_SECONDS if self.music_vocal else PHRASE_CAP_SECONDS
        limit = (
            self.settings.chunk_seconds
            if self.settings.mode == "chunk"
            else min(self.settings.max_seconds, phrase_cap)
        )
        breath_min_length = MUSIC_BREATH_MIN_LENGTH_SECONDS if self.music_vocal else BREATH_MIN_LENGTH_SECONDS
        breath_pause = MUSIC_BREATH_SILENCE_SECONDS if self.music_vocal else BREATH_SILENCE_SECONDS
        breath_split = (
            self.settings.mode == "sentence"
            and length >= breath_min_length
            and self.breath_silence >= min(breath_pause, self.settings.pause_seconds)
        )
        if self.silence >= self.settings.pause_seconds or breath_split or length >= limit:
            forced_split = not breath_split and self.silence < self.settings.pause_seconds and length >= limit
            if forced_split and self.quiet_boundaries:
                if (split := self._quiet_split()) is not None:
                    return [split]
            overlap = MUSIC_OVERLAP_BYTES if self.music_vocal else OVERLAP_BYTES
            tail = bytes(self.audio[-overlap:]) if forced_split and overlap else b""
            windows = self.flush()
            self.carryover = tail
            return windows
        if (self.settings.mode == "sentence" and self.voice_samples >= self.min_preview_samples and
                self.clock - self.last_preview >= self.settings.preview_seconds):
            self.last_preview = self.clock
            if self.quiet_boundaries:
                self.preview_end_sample = self.sample_clock
            return [self._window(False)]
        return []

    def _quiet_split(self):
        """At the cap, move the unfinalized suffix across a sustained dip without replaying it."""
        frames = list(self.boundary_frames)
        floor = self.settings.vad_voice_threshold * 0.5
        quiet_level = max(floor, 0.35 * float(np.median([frame.level for frame in frames])))
        lookback = MUSIC_QUIET_LOOKBACK if self.music_vocal else QUIET_LOOKBACK
        min_samples = MUSIC_QUIET_MIN_SAMPLES if self.music_vocal else QUIET_MIN_SAMPLES
        earliest = max(self.preview_end_sample, self.sample_clock - lookback)
        candidates = []
        for quiet, group in groupby(frames, lambda f: f.vocal_quiet or f.level <= quiet_level):
            if not quiet:
                continue
            run = [frame for frame in group if frame.start >= earliest]
            if not run or run[-1].end - run[0].start < min_samples:
                continue
            cut = run[len(run) // 2].start
            suffix = [frame for frame in frames if frame.start >= cut]
            suffix_voice = sum(frame.samples for frame in suffix if frame.speaking)
            if min(suffix_voice, self.voice_samples - suffix_voice) < self.min_voice_samples:
                continue
            candidates.append((sum(frame.level for frame in run) / len(run), -cut, suffix, suffix_voice))
        if not candidates:
            return None
        _, neg_cut, suffix, suffix_voice = min(candidates, key=lambda candidate: candidate[:2])
        cut = -neg_cut
        byte_offset = len(self.audio) - (self.sample_clock - cut) * 2
        end = cut / RATE
        final = AudioWindow(self.sequence, self.start, end, bytes(self.audio[:byte_offset]), True)
        self.audio = self.audio[byte_offset:]
        self.sequence += 1
        self.start = end
        self.voice_samples = suffix_voice
        self.silence = sum(frame.samples for frame in takewhile(
            lambda frame: not frame.speaking, reversed(suffix)
        )) / RATE
        self.breath_silence = sum(frame.samples for frame in takewhile(
            lambda frame: frame.vocal_quiet, reversed(suffix)
        )) / RATE
        self.last_preview = self.clock
        self.preview_end_sample = cut
        self.boundary_frames = deque(suffix)
        return final

    def _window(self, final: bool):
        return AudioWindow(self.sequence, self.start, self.clock, bytes(self.audio), final)

    def flush(self) -> list[AudioWindow]:
        windows = [self._window(True)] if self.audio and self.voice_samples >= self.min_voice_samples else []
        self.audio.clear()
        self.preroll.clear()
        self.audible_run = 0
        if self.quiet_boundaries:
            self.boundary_frames.clear()
        self.carryover = b""
        self.voice_samples = 0
        self.silence = self.breath_silence = 0.0
        return windows


class StableText:
    """A preview is revisable; its stable prefix can only grow within one utterance."""
    def __init__(self):
        self.previous = ""
        self.stable = ""

    def update(self, text: str) -> str:
        count = 0
        for left, right in zip(self.previous, text):
            if left != right:
                break
            count += 1
        prefix = text[:count]
        if prefix.startswith(self.stable):
            self.stable = prefix
        self.previous = text
        return self.stable
