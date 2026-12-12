"""Метрики качества: CER (посимвольная ошибка), WER, RTF (п. 8 требований).

CER = (S + D + I) / N, где S — замены, D — удаления, I — вставки, N — число символов эталона.
Редакционное расстояние считается векторизованным DP с обратным проходом для разбивки S/D/I.
"""
from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np


def edit_ops(ref: Sequence, hyp: Sequence) -> Tuple[int, int, int]:
    """Возвращает (S, D, I) для двух последовательностей (строки или списки слов)."""
    n, m = len(ref), len(hyp)
    if n == 0:
        return 0, 0, m
    if m == 0:
        return 0, n, 0
    vocab = {}
    r = np.array([vocab.setdefault(x, len(vocab)) for x in ref])
    h = np.array([vocab.setdefault(x, len(vocab)) for x in hyp])
    D = np.zeros((n + 1, m + 1), np.int32)
    D[0] = np.arange(m + 1)
    idx = np.arange(m + 1)
    for i in range(1, n + 1):
        tmp = np.empty(m + 1, np.int32)
        tmp[0] = i
        tmp[1:] = np.minimum(D[i - 1, :-1] + (h != r[i - 1]), D[i - 1, 1:] + 1)
        D[i] = np.minimum.accumulate(tmp - idx) + idx           # учёт вставок (ход по строке)
    i, j, S, De, I = n, m, 0, 0, 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i, j] == D[i - 1, j - 1] + (r[i - 1] != h[j - 1]):
            S += int(r[i - 1] != h[j - 1])
            i, j = i - 1, j - 1
        elif i > 0 and D[i, j] == D[i - 1, j] + 1:
            De += 1
            i -= 1
        else:
            I += 1
            j -= 1
    return S, De, I


def _norm(s: str) -> str:
    return " ".join(s.split())


def cer(refs: List[str], hyps: List[str], ignore_spaces: bool = False) -> float:
    """CER по корпусу: сумма ошибок / сумма длин эталонов."""
    err = tot = 0
    for r, h in zip(refs, hyps):
        r, h = _norm(r), _norm(h)
        if ignore_spaces:
            r, h = r.replace(" ", ""), h.replace(" ", "")
        s, d, i = edit_ops(r, h)
        err += s + d + i
        tot += len(r)
    return err / max(tot, 1)


def wer(refs: List[str], hyps: List[str]) -> float:
    err = tot = 0
    for r, h in zip(refs, hyps):
        rw, hw = r.split(), h.split()
        s, d, i = edit_ops(rw, hw)
        err += s + d + i
        tot += len(rw)
    return err / max(tot, 1)


def rtf(proc_seconds: float, audio_seconds: float) -> float:
    return proc_seconds / audio_seconds if audio_seconds > 0 else float("nan")
