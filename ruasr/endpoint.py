"""Простой энергетический детектор речи и сегментатор потока на высказывания.

Для микрофона нужно решать, когда фраза началась и закончилась. Здесь — лёгкий адаптивный порог
по энергии (оценка уровня шума по тихим участкам). Это намеренно простая замена: позже её можно
заменить нейросетевым VAD, не меняя остальной код (достаточно сохранить интерфейс `push`).
"""
from __future__ import annotations

from collections import deque
from typing import Deque, List, Optional, Tuple

import numpy as np


class Segmenter:
    """push(chunk) -> список событий:
         ("start", preroll_audio) — началась речь (с небольшим захватом тишины перед ней);
         ("audio", frame_audio)   — аудио внутри высказывания;
         ("end",   None)          — высказывание закончилось (после паузы `end_silence_s`).
    """

    def __init__(self, sample_rate: int = 16000, frame_ms: float = 20.0, margin_db: float = 12.0,
                 abs_min_db: float = -58.0, start_frames: int = 3, end_silence_s: float = 0.8,
                 min_speech_s: float = 0.15, preroll_s: float = 0.3, max_utt_s: float = 30.0):
        self.sr = sample_rate
        self.fl = int(sample_rate * frame_ms / 1000.0)
        self.frame_s = frame_ms / 1000.0
        self.margin_db, self.abs_min_db = margin_db, abs_min_db
        self.start_frames = start_frames
        self.end_frames = max(1, int(round(end_silence_s / self.frame_s)))
        self.min_speech_frames = max(1, int(round(min_speech_s / self.frame_s)))
        self.max_frames = int(max_utt_s / self.frame_s)
        self._preroll: Deque[np.ndarray] = deque(maxlen=max(1, int(round(preroll_s / self.frame_s))))
        self._rest = np.zeros(0, np.float32)
        self._floor: Optional[float] = None
        self._in_speech = False
        self._run = 0           # подряд идущие «речевые» кадры (в состоянии тишины)
        self._quiet = 0         # подряд идущие тихие кадры (в состоянии речи)
        self._n_frames = 0      # длина текущего высказывания
        self._speech_frames = 0

    @property
    def in_speech(self) -> bool:
        return self._in_speech

    @staticmethod
    def _db(frame: np.ndarray) -> float:
        return 10.0 * np.log10(float(np.mean(frame * frame)) + 1e-10)

    def push(self, chunk: np.ndarray) -> List[Tuple[str, Optional[np.ndarray]]]:
        events: List[Tuple[str, Optional[np.ndarray]]] = []
        x = np.concatenate([self._rest, np.asarray(chunk, np.float32)])
        n = len(x) // self.fl
        self._rest = x[n * self.fl:]
        for i in range(n):
            fr = x[i * self.fl:(i + 1) * self.fl]
            level = self._db(fr)
            if self._floor is None:
                self._floor = level
            thr = max(self._floor + self.margin_db, self.abs_min_db)
            is_speech = level > thr
            if not self._in_speech:
                # шумовой порог подстраиваем только по тихим участкам
                if not is_speech:
                    self._floor += (level - self._floor) * (0.2 if level < self._floor else 0.02)
                self._preroll.append(fr)
                self._run = self._run + 1 if is_speech else 0
                if self._run >= self.start_frames:
                    self._in_speech = True
                    self._quiet = 0
                    self._n_frames = len(self._preroll)
                    self._speech_frames = self._run
                    events.append(("start", np.concatenate(list(self._preroll))))
                    self._preroll.clear()
            else:
                events.append(("audio", fr))
                self._n_frames += 1
                if is_speech:
                    self._quiet = 0
                    self._speech_frames += 1
                else:
                    self._quiet += 1
                if self._quiet >= self.end_frames or self._n_frames >= self.max_frames:
                    events.append(("end", None))
                    self._in_speech = False
                    self._run = 0
                    self._preroll.clear()
        return events

    def flush(self) -> List[Tuple[str, Optional[np.ndarray]]]:
        """Конец потока: если речь ещё идёт — закрыть высказывание."""
        if self._in_speech:
            self._in_speech = False
            return [("end", None)]
        return []
