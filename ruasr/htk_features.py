"""Файлы признаков в формате HTK (.mfc / .htk) — стандартный бинарный формат параметров речи.

Структура файла (все числа big-endian):
    заголовок 12 байт:  nSamples int32 | sampPeriod int32 (в единицах 100 нс; 10 мс = 100000)
                        | sampSize int16 (байт на кадр = dim*4) | parmKind int16
    данные:             nSamples * dim значений float32
Мы пишем parmKind = MFCC_0_D_A_Z:  MFCC (6) + _0 (c0 в конце) + _D (Δ) + _A (ΔΔ) + _Z (нормировка среднего).
Читаются такими же файлами HTK, Kaldi (copy-feats с HTK-ридером) и др.; сжатые (_C) не поддерживаются.
"""
from __future__ import annotations

import struct
from typing import Tuple

import numpy as np

MFCC = 6
Q_E, Q_N, Q_D, Q_A, Q_C, Q_Z, Q_K, Q_0 = 0o100, 0o200, 0o400, 0o1000, 0o2000, 0o4000, 0o10000, 0o20000
MFCC_0_D_A_Z = MFCC | Q_0 | Q_D | Q_A | Q_Z      # = 11014
KIND_NAME = "MFCC_0_D_A_Z"


def write_htk(path: str, feats: np.ndarray, frame_shift_s: float = 0.01, kind: int = MFCC_0_D_A_Z) -> None:
    feats = np.asarray(feats, dtype=">f4")
    n, dim = feats.shape
    with open(path, "wb") as f:
        f.write(struct.pack(">iihh", n, int(round(frame_shift_s * 1e7)), dim * 4, kind))
        f.write(feats.tobytes())


def read_htk(path: str) -> Tuple[np.ndarray, float, int]:
    """-> (признаки (n, dim) float32, шаг кадра в секундах, parmKind)."""
    with open(path, "rb") as f:
        head = f.read(12)
        if len(head) < 12:
            raise ValueError(f"{path}: файл короче заголовка HTK")
        n, period, size, kind = struct.unpack(">iihh", head)
        if kind & Q_C:
            raise ValueError(f"{path}: сжатые признаки HTK (_C) не поддерживаются")
        if size <= 0 or size % 4:
            raise ValueError(f"{path}: некорректный sampSize={size}")
        data = np.frombuffer(f.read(), dtype=">f4")
    dim = size // 4
    if data.size != n * dim:
        raise ValueError(f"{path}: в заголовке {n}x{dim} значений, в файле {data.size}")
    return data.reshape(n, dim).astype(np.float32), period * 1e-7, kind


def htk_num_frames(path: str) -> int:
    """Число кадров по заголовку (без чтения данных)."""
    with open(path, "rb") as f:
        return struct.unpack(">i", f.read(4))[0]
