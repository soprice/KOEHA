import threading
from collections import deque

import numpy as np

from koeha.audio.capture import RATE
from koeha.audio.segmentation import Segmenter
from koeha.core.events import AudioWindow, Caption
from koeha.core.settings import MUSIC_VOCAL_VAD

VOCAL_HP_STOP_HZ = 60.0
VOCAL_HP_PASS_HZ = 100.0
VOCAL_LP_PASS_HZ = 7000.0
VOCAL_LP_STOP_HZ = 7600.0
VOCAL_LP_FLOOR = 0.15


def filter_vocal_band(pcm: bytes, rate: int = RATE) -> bytes:
    """Apply a lightweight linear-phase vocal bandpass EQ (100-7000 Hz) for music-vocal ASR.

    Cuts sub-bass/kick drum (< 90 Hz) and attenuates extreme high-end cymbal energy (> 7.2 kHz)
    while keeping vocal fundamentals, harmonics and consonant clarity flat.
    """
    if len(pcm) < 4:
        return pcm
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
    if np.all(samples == samples[0]):
        return pcm
    freqs = np.fft.rfftfreq(len(samples), d=1.0 / rate)
    gain = np.ones_like(freqs, dtype=np.float32)
    gain[freqs <= VOCAL_HP_STOP_HZ] = 0.0
    hp_ramp = (freqs > VOCAL_HP_STOP_HZ) & (freqs < VOCAL_HP_PASS_HZ)
    if np.any(hp_ramp):
        gain[hp_ramp] = 0.5 * (1.0 - np.cos(
            np.pi * (freqs[hp_ramp] - VOCAL_HP_STOP_HZ) / (VOCAL_HP_PASS_HZ - VOCAL_HP_STOP_HZ)
        ))
    lp_ramp = (freqs > VOCAL_LP_PASS_HZ) & (freqs < VOCAL_LP_STOP_HZ)
    if np.any(lp_ramp):
        taper = 0.5 * (1.0 + np.cos(
            np.pi * (freqs[lp_ramp] - VOCAL_LP_PASS_HZ) / (VOCAL_LP_STOP_HZ - VOCAL_LP_PASS_HZ)
        ))
        gain[lp_ramp] = VOCAL_LP_FLOOR + (1.0 - VOCAL_LP_FLOOR) * taper
    gain[freqs >= VOCAL_LP_STOP_HZ] = VOCAL_LP_FLOOR
    filtered = np.fft.irfft(np.fft.rfft(samples) * gain, n=len(samples))
    return np.clip(np.rint(filtered), -32768.0, 32767.0).astype("<i2").tobytes()


class Overloaded(RuntimeError):
    pass


class WindowQueue:
    """Replace expendable previews, preserve every final or fail explicitly."""
    def __init__(self, capacity=8):
        self.items = deque()
        self.capacity = capacity
        self.closed = False
        self.condition = threading.Condition()

    def put(self, window, block=False):
        with self.condition:
            if block:
                self.condition.wait_for(lambda: len(self.items) < self.capacity or self.closed)
            if self.closed:
                return
            if window.final:
                # Drop any pending speculative previews so final captions never wait behind them.
                self.items = deque(w for w in self.items if w.final)
            else:
                if any(w.final for w in self.items):
                    return
                self.items = deque(w for w in self.items if w.final or w.id != window.id)
            if len(self.items) >= self.capacity:
                if not window.final:
                    return
                self.items = deque(w for w in self.items if w.final)
                if len(self.items) >= self.capacity:
                    raise Overloaded("Recognition cannot keep up. Stop and choose a faster model or longer chunks.")
            self.items.append(window)
            self.condition.notify()

    def get(self):
        with self.condition:
            self.condition.wait_for(lambda: self.items or self.closed)
            result = self.items.popleft() if self.items else None
            self.condition.notify_all()
            return result

    def finish(self):
        with self.condition:
            self.closed = True
            self.condition.notify_all()


class LivePipeline:
    def __init__(self, settings, decoder, on_caption, on_level=lambda _: None, on_error=lambda _: None,
                 realtime=True, detector=None, separator=None):
        self.settings = settings
        self.decoder = decoder
        self.on_caption = on_caption
        self.on_level = on_level
        self.on_error = on_error
        self.stop = threading.Event()
        self.queue = WindowQueue()
        self.failure = None
        self._error_lock = threading.Lock()
        self.realtime = realtime
        self.detector = detector
        self.separator = separator

    def _fail(self, error, other_queue=None):
        notify = False
        with self._error_lock:
            if self.failure is None:
                self.failure = error
                notify = True
        self.stop.set()
        self.queue.finish()
        if other_queue is not None and other_queue is not self.queue:
            other_queue.finish()
        if notify:
            self.on_error(str(error))

    def run(self, audio):
        use_prep_stage = self.settings.vad_profile == MUSIC_VOCAL_VAD and self.separator is not None
        prepared_queue = WindowQueue() if use_prep_stage else None
        prep_worker = (
            threading.Thread(target=self._prepare_worker, args=(prepared_queue,), name="koeha-vocal-prep")
            if use_prep_stage
            else None
        )
        decode_queue = prepared_queue if use_prep_stage else self.queue
        worker = threading.Thread(
            target=self._decode,
            args=(decode_queue,),
            kwargs={"prepared": use_prep_stage},
            name="koeha-recognition",
        )
        if prep_worker is not None:
            prep_worker.start()
        worker.start()
        segmenter = Segmenter(self.settings, self.detector, quiet_boundaries=True)
        try:
            for pcm in audio:
                if self.stop.is_set():
                    break
                if pcm is None:
                    for window in segmenter.flush():
                        self.queue.put(window, block=not self.realtime)
                    if self.detector is not None and hasattr(self.detector, "reset"):
                        self.detector.reset()
                    self.on_level(0.0)
                    continue
                for window in segmenter.push(pcm):
                    if self.realtime or window.final:
                        self.queue.put(window, block=not self.realtime)
                self.on_level(segmenter.level)
            for window in segmenter.flush():
                self.queue.put(window, block=not self.realtime)
        except Exception as error:
            self._fail(error, prepared_queue)
        finally:
            self.stop.set()
            self.queue.finish()
            if prep_worker is not None:
                prep_worker.join()
            worker.join()
            close = getattr(audio, "close", None)
            if close:
                close()
        if self.failure:
            raise RuntimeError(str(self.failure)) from self.failure

    def _prepare_worker(self, output_queue):
        try:
            while (window := self.queue.get()) is not None:
                if self.stop.is_set() and not window.final:
                    continue
                pcm = self._prepare_audio(window)
                prepared = AudioWindow(window.id, window.start, window.end, pcm, window.final)
                output_queue.put(prepared, block=not self.realtime)
        except Exception as error:
            self._fail(error, output_queue)
        finally:
            output_queue.finish()

    def _decode(self, input_queue, *, prepared=False):
        try:
            while (window := input_queue.get()) is not None:
                if self.stop.is_set() and not window.final:
                    continue
                pcm = window.pcm if prepared else self._prepare_audio(window)
                text = self.decoder.decode(pcm).strip()
                self.on_caption(Caption(window.id, window.start, window.end, text, window.final))
        except Exception as error:
            self._fail(error, input_queue)

    def _prepare_audio(self, window):
        if self.settings.vad_profile != MUSIC_VOCAL_VAD:
            return window.pcm
        if self.separator is not None and (window.final or getattr(self.separator, "using_gpu", False)):
            return self.separator.separate(window.pcm)
        return filter_vocal_band(window.pcm)
