"""Принудительное выравнивание (forced alignment) для обучения GMM-HMM.

Для каждой реплики строится граф состояний: [sil] слово1 [sil] слово2 ... [sil], где паузы
между словами и по краям НЕОБЯЗАТЕЛЬНЫ (дуги-«обходы»). Затем Viterbi находит лучшую
последовательность состояний по кадрам. Граф задаётся списком дуг (src, dst, log p),
поэтому тот же код работает с любой топологией.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from .acoustic import STATES_PER_PHONE

NEG = -1e30


@dataclass
class UttGraph:
    pid: np.ndarray          # (N,) номер «глобального» состояния модели (фонема*3 + k) для узла графа
    src: np.ndarray          # дуги, отсортированы по dst
    dst: np.ndarray
    lp: np.ndarray
    starts: np.ndarray       # начало сегмента каждого dst в массиве дуг
    init_lp: np.ndarray      # (N,) log-вероятность начать в узле
    final: np.ndarray        # (N,) bool: допустимые конечные узлы
    mandatory: np.ndarray    # узлы обязательной цепочки (для равномерной инициализации)
    n_min_frames: int        # минимум кадров, чтобы пройти все фонемы


def build_graph(words: List[List[int]], sil_id: int, trans_self: np.ndarray, sil_prob: float) -> UttGraph:
    """words — список слов, каждое — список индексов фонем."""
    insts: List[Tuple[int, int, bool]] = []     # (фонема, тип: 0 фонема/1 sil-начало/2 sil-между/3 sil-конец, последняя в слове)
    insts.append((sil_id, 1, False))
    for wi, w in enumerate(words):
        if wi > 0:
            insts.append((sil_id, 2, False))
        for pi, ph in enumerate(w):
            insts.append((ph, 0, pi == len(w) - 1))
    insts.append((sil_id, 3, False))
    n = len(insts)
    N = n * STATES_PER_PHONE

    ts = np.clip(trans_self, 1e-4, 1 - 1e-4)
    lt, lf = np.log(ts), np.log(1.0 - ts)
    lsil, lnosil = np.log(sil_prob), np.log(1.0 - sil_prob)

    pid = np.empty(N, np.int64)
    arcs: List[Tuple[int, int, float]] = []
    for i, (ph, kind, last) in enumerate(insts):
        g0 = i * STATES_PER_PHONE
        for k in range(3):
            pid[g0 + k] = ph * 3 + k
            arcs.append((g0 + k, g0 + k, lt[ph * 3 + k]))
        arcs.append((g0, g0 + 1, lf[ph * 3]))
        arcs.append((g0 + 1, g0 + 2, lf[ph * 3 + 1]))
        e = lf[ph * 3 + 2]
        if kind == 3:
            continue
        if kind in (1, 2):
            arcs.append((g0 + 2, (i + 1) * 3, e))
        elif not last:
            arcs.append((g0 + 2, (i + 1) * 3, e))
        else:
            arcs.append((g0 + 2, (i + 1) * 3, e + lsil))                 # в паузу
            if insts[i + 1][1] == 2:
                arcs.append((g0 + 2, (i + 2) * 3, e + lnosil))           # сразу в следующее слово

    arcs.sort(key=lambda a: a[1])
    src = np.array([a[0] for a in arcs], np.int64)
    dst = np.array([a[1] for a in arcs], np.int64)
    lp = np.array([a[2] for a in arcs], np.float64)
    starts = np.searchsorted(dst, np.arange(N))

    init = np.full(N, NEG)
    init[0] = 0.0
    init[3] = 0.0                                                         # можно начать сразу с первой фонемы
    final = np.zeros(N, bool)
    final[N - 1] = True
    final[N - 4] = True                                                   # последняя фонема последнего слова
    mand = np.array([i * 3 + k for i, (_, kind, _) in enumerate(insts) if kind != 2 for k in range(3)])
    n_ph = sum(len(w) for w in words)
    return UttGraph(pid, src, dst, lp, starts, init, final, mand, 3 * n_ph)


def viterbi(g: UttGraph, emit: np.ndarray) -> Tuple[Optional[np.ndarray], float]:
    """emit: (T, N) log p(x_t | узел). Возвращает (путь по узлам (T,), лучший лог-score) либо (None, -inf)."""
    T, N = emit.shape
    A = len(g.src)
    arc_idx = np.arange(A)
    delta = g.init_lp + emit[0]
    bp = np.zeros((T, N), np.int32)
    for t in range(1, T):
        cand = delta[g.src] + g.lp
        m = np.maximum.reduceat(cand, g.starts)
        eq = cand >= m[g.dst]
        bp[t] = np.minimum.reduceat(np.where(eq, arc_idx, A), g.starts)
        delta = m + emit[t]
    fin = np.where(g.final, delta, NEG)
    j = int(np.argmax(fin))
    if fin[j] <= NEG / 2:
        return None, float("-inf")
    path = np.empty(T, np.int64)
    path[T - 1] = j
    for t in range(T - 1, 0, -1):
        j = int(g.src[bp[t, j]])
        path[t - 1] = j
    return path, float(fin[path[T - 1]])


def uniform_path(g: UttGraph, T: int) -> np.ndarray:
    """Равномерная сегментация по обязательной цепочке (инициализация «плоского старта»)."""
    states = g.mandatory
    return states[(np.arange(T) * len(states)) // T]
