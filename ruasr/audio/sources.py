"""Источники аудио для потокового распознавания.

Все источники — итераторы блоков float32 (моно, 16 кГц):
  * MicrophoneSource — микрофон системы через PortAudio (библиотека sounddevice);
  * FileSource       — WAV-файл (опционально «в реальном времени» — имитация микрофона);
  * StdinSource      — сырой PCM s16le 16 кГц из stdin, например:
        arecord -f S16_LE -r 16000 -c 1 | python -m ruasr live --model M --source stdin
        ffmpeg -i video.mp4 -ar 16000 -ac 1 -f s16le - | python -m ruasr live --model M --source stdin
"""
from __future__ import annotations

import queue
import sys
import time
from typing import Iterator, List, Optional

import numpy as np

from ruasr.audio.io import StreamResampler, load_audio


def _import_sounddevice():
    try:
        import sounddevice as sd
        return sd
    except ImportError as e:
        raise RuntimeError("Для работы с микрофоном установите sounddevice: pip install sounddevice") from e
    except OSError as e:  # нет библиотеки PortAudio
        raise RuntimeError(
            "Не найдена системная библиотека PortAudio.\n"
            "  Linux:  sudo apt install libportaudio2\n"
            "  macOS:  brew install portaudio\n"
            "  Windows: входит в колесо sounddevice (pip install sounddevice)"
        ) from e


def list_input_devices() -> List[str]:
    sd = _import_sounddevice()
    out = []
    default_in = sd.default.device[0]
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0:
            mark = " (по умолчанию)" if i == default_in else ""
            out.append(f"[{i}] {d['name']}  — {int(d['default_samplerate'])} Гц, каналов: {d['max_input_channels']}{mark}")
    return out


class MicrophoneSource:
    """Захват с микрофона. Если устройство не поддерживает 16 кГц, захват идёт на его частоте
    и ресемплится потоково."""

    def __init__(self, device=None, sample_rate: int = 16000, block_ms: float = 100.0, max_queue_s: float = 30.0):
        self.sd = _import_sounddevice()
        self.sample_rate = sample_rate
        if isinstance(device, str) and device.isdigit():
            device = int(device)
        info = self.sd.query_devices(device, "input")
        self.device_name = info["name"]
        self.capture_sr = None
        for sr in (sample_rate, int(info["default_samplerate"])):
            try:
                self.sd.check_input_settings(device=device, samplerate=sr, channels=1, dtype="float32")
                self.capture_sr = sr
                break
            except Exception:
                continue
        if self.capture_sr is None:
            raise RuntimeError(f"Устройство «{self.device_name}» не принимает ни {sample_rate} Гц, ни свою частоту по умолчанию")
        self._resampler = StreamResampler(self.capture_sr, sample_rate)
        self._q: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=max(10, int(max_queue_s * 1000 / block_ms)))
        self.dropped_blocks = 0
        self.overflows = 0
        self._stream = self.sd.InputStream(
            device=device, channels=1, samplerate=self.capture_sr, dtype="float32",
            blocksize=int(self.capture_sr * block_ms / 1000.0), callback=self._callback)
        self._stop = False

    def _callback(self, indata, frames, time_info, status):   # вызывается потоком PortAudio
        if status:
            self.overflows += 1
        try:
            self._q.put_nowait(indata[:, 0].copy())
        except queue.Full:
            self.dropped_blocks += 1

    def __iter__(self) -> Iterator[np.ndarray]:
        self._stream.start()
        try:
            while not self._stop:
                try:
                    block = self._q.get(timeout=0.5)
                except queue.Empty:
                    continue
                out = self._resampler.process(block)
                if len(out):
                    yield out
        finally:
            self.close()

    def close(self) -> None:
        self._stop = True
        try:
            self._stream.stop()
            self._stream.close()
        except Exception:
            pass


class FileSource:
    """WAV-файл блоками. realtime=True — подаёт блоки с темпом реального времени (имитация микрофона)."""

    def __init__(self, path: str, sample_rate: int = 16000, block_ms: float = 100.0, realtime: bool = False,
                 tail_silence_s: float = 1.0):
        self.wave = load_audio(path, sample_rate)
        self.sample_rate = sample_rate
        self.block = max(1, int(sample_rate * block_ms / 1000.0))
        self.realtime = realtime
        self.tail = int(tail_silence_s * sample_rate)   # хвост тишины, чтобы детектор конца фразы сработал

    def __iter__(self) -> Iterator[np.ndarray]:
        w = np.concatenate([self.wave, np.zeros(self.tail, np.float32)])
        t0 = time.perf_counter()
        for i in range(0, len(w), self.block):
            if self.realtime:
                delay = i / self.sample_rate - (time.perf_counter() - t0)
                if delay > 0:
                    time.sleep(delay)
            yield w[i:i + self.block]

    def close(self) -> None:
        pass


class StdinSource:
    """Сырой PCM s16le, 16 кГц, моно из stdin."""

    def __init__(self, sample_rate: int = 16000, block_ms: float = 100.0):
        self.sample_rate = sample_rate
        self.nbytes = int(sample_rate * block_ms / 1000.0) * 2

    def __iter__(self) -> Iterator[np.ndarray]:
        stream = sys.stdin.buffer
        while True:
            raw = stream.read(self.nbytes)
            if not raw:
                return
            raw = raw[:len(raw) // 2 * 2]
            yield np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0

    def close(self) -> None:
        pass
