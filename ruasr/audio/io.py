"""Загрузка и ресемплинг аудио. Без тяжёлых зависимостей: WAV читается стандартным модулем wave."""
from __future__ import annotations

import math
import wave
from typing import Tuple

import numpy as np

try:  # scipy — необязательная зависимость
    from scipy.signal import resample_poly as _resample_poly
except Exception:  # pragma: no cover
    _resample_poly = None


def to_float32(samples: np.ndarray) -> np.ndarray:
    """int16 -> float32 в диапазоне [-1, 1); float оставляет как есть."""
    samples = np.asarray(samples)
    if samples.dtype == np.int16:
        return samples.astype(np.float32) / 32768.0
    if samples.dtype == np.int32:
        return samples.astype(np.float32) / 2147483648.0
    return samples.astype(np.float32, copy=False)


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Ресемплинг целого сигнала (для файлов). Для потока используйте StreamResampler."""
    if sr_in == sr_out:
        return x.astype(np.float32, copy=False)
    g = math.gcd(sr_in, sr_out)
    up, down = sr_out // g, sr_in // g
    if _resample_poly is not None:
        return _resample_poly(x, up, down).astype(np.float32)
    n_out = int(round(len(x) * sr_out / sr_in))
    t_out = np.arange(n_out) * (sr_in / sr_out)
    return np.interp(t_out, np.arange(len(x)), x).astype(np.float32)


class StreamResampler:
    """Потоковый ресемплер (для микрофонов, не поддерживающих 16 кГц напрямую).

    Каждый блок обрабатывается вместе с «контекстом» предыдущих отсчётов, чтобы на стыках
    блоков не возникало артефактов фильтра. Задержка ~10 мс.
    """

    def __init__(self, sr_in: int, sr_out: int):
        self.sr_in, self.sr_out = sr_in, sr_out
        g = math.gcd(sr_in, sr_out)
        self.up, self.down = sr_out // g, sr_in // g
        self._passthrough = sr_in == sr_out
        self._ctx_in = self.down * 3      # контекст слева (вход), кратен down
        self._hold_in = self.down         # «хвост», который выдаётся со следующим блоком
        self._buf = np.zeros(0, np.float32)
        self._primed = False

    def process(self, x: np.ndarray) -> np.ndarray:
        x = x.astype(np.float32, copy=False)
        if self._passthrough:
            return x
        if not self._primed:
            # слева ставим нулевой контекст, чтобы выход был выровнен с началом потока
            self._buf = np.zeros(self._ctx_in + self._hold_in, np.float32)
            self._primed = True
        buf = np.concatenate([self._buf, x])
        n_use = (len(buf) // self.down) * self.down
        if n_use <= self._ctx_in + self._hold_in:
            self._buf = buf
            return np.zeros(0, np.float32)
        work = buf[:n_use]
        y = resample(work, self.sr_in, self.sr_out)
        ctx_out = self._ctx_in * self.up // self.down
        hold_out = self._hold_in * self.up // self.down
        out = y[ctx_out:len(y) - hold_out]
        # оставляем: контекст + хвост + нерастраченный остаток
        keep = self._ctx_in + self._hold_in
        self._buf = np.concatenate([work[-keep:], buf[n_use:]])
        return out.astype(np.float32)


def read_wav(path: str) -> Tuple[np.ndarray, int]:
    """Читает WAV (PCM 8/16/24/32 бит). Возвращает (float32 моно, sample_rate)."""
    try:
        with wave.open(path, "rb") as w:
            n_ch, width, sr, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
            raw = w.readframes(n)
    except wave.Error:
        return _read_with_soundfile(path)
    if width == 2:
        x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 1:
        x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        v = b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16)
        v = np.where(v >= 1 << 23, v - (1 << 24), v)
        x = v.astype(np.float32) / (1 << 23)
    elif width == 4:
        x = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Неподдерживаемая разрядность WAV: {width * 8} бит ({path})")
    if n_ch > 1:
        x = x.reshape(-1, n_ch).mean(axis=1)
    return x, sr


def _read_with_soundfile(path: str) -> Tuple[np.ndarray, int]:
    try:
        import soundfile as sf
    except ImportError as e:
        raise RuntimeError(
            f"Не удалось прочитать {path} как PCM WAV. Конвертируйте файл:\n"
            f"  ffmpeg -i входной_файл -ar 16000 -ac 1 -c:a pcm_s16le выход.wav\n"
            f"или установите soundfile (pip install soundfile)."
        ) from e
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    return x.mean(axis=1).astype(np.float32), sr


def load_audio(path: str, target_sr: int = 16000) -> np.ndarray:
    """Загружает файл, приводит к моно float32 с частотой target_sr."""
    if str(path).lower().endswith((".flac", ".opus", ".ogg")):
        from .archive import audio_input
        if ".tar#" in str(path):
            x, sr = _read_with_soundfile(audio_input(path))
            return resample(x, sr, target_sr)
        import subprocess
        from pathlib import Path
        # Decode at native rate, then use the same resampling path as WAV.
        try:
            x, sr = _read_with_soundfile(path)
        except RuntimeError:
            cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(Path(path).resolve()),
                   "-ac", "1", "-ar", str(target_sr), "-f", "f32le", "pipe:1"]
            try:
                return np.frombuffer(subprocess.check_output(cmd), dtype="<f4")
            except FileNotFoundError as exc:
                raise RuntimeError(f"Cannot decode {path}: install FFmpeg on PATH or soundfile with Opus support") from exc
    else:
        x, sr = read_wav(str(path))
    return resample(x, sr, target_sr)


def write_wav(path: str, x: np.ndarray, sr: int = 16000) -> None:
    x = np.clip(np.asarray(x, dtype=np.float32), -1.0, 1.0)
    pcm = (x * 32767.0).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
