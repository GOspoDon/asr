"""Извлечение признаков (потоково и целиком): 13 MFCC + Δ + ΔΔ = 39 чисел на кадр.

Конвейер (один и тот же код для обучения и для микрофона — результат не зависит от размера блоков):
  1. кадры 25 мс с шагом 10 мс;  на кадре: вычесть среднее, пред-акцент 0.97, окно Хэмминга
  2. |FFT|² (512) -> 26 мел-фильтров -> log -> DCT-II -> c0..c12 -> лифтер 22     [13 чисел]
  3. CMN: вычитание скользящего среднего (окно 300 кадров, каузальное) с начальным средним cmn_prior
  4. Δ и ΔΔ: регрессия по ±2 кадрам (задержка 4 кадра = 40 мс)                   [13 + 13 чисел]
  5. порядок внутри блока — как в HTK: c1..c12, c0 (то же для Δ и ΔΔ)             [итого 39]
Итоговый вектор: [c1..c12, c0 | Δc1..Δc12, Δc0 | ΔΔc1..ΔΔc12, ΔΔc0]  = формат HTK MFCC_0_D_A_Z.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .config import FeatureConfig

# порог ~ уровень шума квантования 16 бит: цифровой ноль не уводит признаки далеко от обычной тишины
_LOG_FLOOR = 1e-8
_CTX = 4      # кадров контекста справа (и слева) для Δ+ΔΔ


def _mel_filterbank(sr: int, n_fft: int, n_mels: int, low: float, high: float) -> np.ndarray:
    hz2mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)
    mel2hz = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    hz_pts = mel2hz(np.linspace(hz2mel(low), hz2mel(high), n_mels + 2))
    bins = np.arange(n_fft // 2 + 1) * sr / n_fft
    fb = np.zeros((n_mels, n_fft // 2 + 1))
    for m in range(n_mels):
        l, c, r = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        fb[m] = np.maximum(0.0, np.minimum((bins - l) / (c - l), (r - bins) / (r - c)))
    return fb


def to_htk_order(x: np.ndarray, n_ceps: int) -> np.ndarray:
    """(n, 3*C) в порядке [c0..c12 | Δ0..Δ12 | ΔΔ0..ΔΔ12] -> блоки [c1..c12,c0] (как в HTK)."""
    n = x.shape[0]
    b = x.reshape(n, 3, n_ceps)
    return np.concatenate([b[:, :, 1:], b[:, :, :1]], axis=2).reshape(n, 3 * n_ceps)


class FeatureExtractor:
    """    fe = FeatureExtractor(cfg, cmn_prior)
        feats = fe.accept(chunk)   # новые готовые кадры (может быть 0 строк)
        feats = fe.flush()         # конец высказывания: хвост (последние 4 кадра)
        fe.reset()                 # новое высказывание
        feats = fe.extract(wave)   # весь сигнал сразу (reset + accept + flush)
    cmn_prior — начальное среднее статических c0..c12 (порядок c0..c12), длина n_ceps."""

    def __init__(self, cfg: FeatureConfig, cmn_prior: Optional[np.ndarray] = None):
        self.cfg = cfg
        sr, C = cfg.sample_rate, cfg.n_ceps
        self.frame_len = int(round(sr * cfg.frame_length_ms / 1000.0))
        self.shift = int(round(sr * cfg.frame_shift_ms / 1000.0))
        self._win = np.hamming(self.frame_len).astype(np.float32)
        self._fb = _mel_filterbank(sr, cfg.n_fft, cfg.n_mels, cfg.low_freq, cfg.high_freq).astype(np.float32)
        n, k = np.arange(cfg.n_mels), np.arange(C)[:, None]
        self._dct = (np.sqrt(2.0 / cfg.n_mels) * np.cos(np.pi * k * (n + 0.5) / cfg.n_mels)).astype(np.float32)
        self._lift = (1.0 + 0.5 * cfg.lifter * np.sin(np.pi * np.arange(C) / cfg.lifter)).astype(np.float32) \
            if cfg.lifter > 0 else np.ones(C, np.float32)
        self.cmn_prior = np.zeros(C) if cmn_prior is None else np.asarray(cmn_prior, dtype=np.float64)
        if len(self.cmn_prior) != C:
            raise ValueError(f"cmn_prior: длина {len(self.cmn_prior)}, ожидалось {C}")
        self.reset()

    def reset(self) -> None:
        C = self.cfg.n_ceps
        self._rest = np.zeros(0, np.float32)
        self._raw_hist = np.zeros((0, C))
        self._S = np.zeros((0, C))
        self._base = 0
        self._next = 0
        self._total = 0
        self._flushed = False

    # ---- шаги 1–2
    def _static(self, frames: np.ndarray) -> np.ndarray:
        cfg = self.cfg
        f = frames - frames.mean(axis=1, keepdims=True)
        g = np.empty_like(f)
        g[:, 0] = f[:, 0] * (1.0 - cfg.preemphasis)
        g[:, 1:] = f[:, 1:] - cfg.preemphasis * f[:, :-1]
        g *= self._win
        spec = np.abs(np.fft.rfft(g, cfg.n_fft, axis=1)) ** 2
        logmel = np.log(np.maximum(spec @ self._fb.T, _LOG_FLOOR))
        return ((logmel @ self._dct.T) * self._lift).astype(np.float64)

    def static_frames(self, samples: np.ndarray) -> np.ndarray:
        """Статические c0..c12 всего сигнала без CMN (для оценки cmn_prior по корпусу)."""
        x = np.asarray(samples, dtype=np.float32)
        L, H = self.frame_len, self.shift
        if len(x) < L:
            return np.zeros((0, self.cfg.n_ceps))
        n = 1 + (len(x) - L) // H
        win = np.lib.stride_tricks.sliding_window_view(x, L)[::H][:n]
        return np.concatenate([self._static(win[i:i + 2048]) for i in range(0, n, 2048)])

    # ---- шаг 3
    def _cmn(self, raw: np.ndarray) -> np.ndarray:
        W, pw = self.cfg.cmn_window, self.cfg.cmn_prior_weight
        if W <= 0:
            return raw
        h = len(self._raw_hist)
        allr = np.concatenate([self._raw_hist, raw])
        cs = np.vstack([np.zeros((1, allr.shape[1])), np.cumsum(allr, axis=0)])
        k = np.arange(h, h + len(raw))
        start = np.maximum(0, k - W + 1)
        mean = (cs[k + 1] - cs[start] + pw * self.cmn_prior) / ((k + 1 - start)[:, None] + pw)
        self._raw_hist = allr[-(W - 1):] if W > 1 else allr[:0]
        return raw - mean

    # ---- потоковый интерфейс
    def accept(self, samples: np.ndarray) -> np.ndarray:
        x = np.concatenate([self._rest, np.asarray(samples, dtype=np.float32)])
        L, H = self.frame_len, self.shift
        if len(x) < L:
            self._rest = x
            return self._empty()
        n = 1 + (len(x) - L) // H
        win = np.lib.stride_tricks.sliding_window_view(x, L)[::H][:n]
        raw = np.concatenate([self._static(win[i:i + 2048]) for i in range(0, n, 2048)])
        self._rest = x[n * H:].copy()
        return self._push(self._cmn(raw), flush=False)

    def flush(self) -> np.ndarray:
        return self._push(np.zeros((0, self.cfg.n_ceps)), flush=True)

    def extract(self, samples: np.ndarray) -> np.ndarray:
        self.reset()
        a, b = self.accept(samples), self.flush()
        return np.concatenate([a, b]) if len(b) else a

    def _empty(self) -> np.ndarray:
        return np.zeros((0, self.cfg.feat_dim), np.float32)

    # ---- шаги 4–5
    def _push(self, S: np.ndarray, flush: bool) -> np.ndarray:
        if len(S) and self._total == 0:
            self._S = np.repeat(S[:1], _CTX, axis=0)
            self._base = -_CTX
        if len(S):
            self._S = np.concatenate([self._S, S])
            self._total += len(S)
        if flush and self._total > 0 and not self._flushed:
            self._S = np.concatenate([self._S, np.repeat(self._S[-1:], _CTX, axis=0)])
            self._flushed = True
        if self._total == 0:
            return self._empty()
        last_emit = self._base + len(self._S) - 1 - _CTX
        if last_emit < self._next:
            return self._empty()
        A = self._S
        a, b = self._next - self._base, last_emit - self._base
        rr = np.arange(a - 2, b + 3)
        D = (A[rr + 1] - A[rr - 1] + 2.0 * (A[rr + 2] - A[rr - 2])) / 10.0
        j = np.arange(2, 2 + (b - a + 1))
        DD = (D[j + 1] - D[j - 1] + 2.0 * (D[j + 2] - D[j - 2])) / 10.0
        out = np.hstack([A[a:b + 1], D[2:2 + (b - a + 1)], DD])
        out = to_htk_order(out, self.cfg.n_ceps).astype(np.float32)
        self._next = last_emit + 1
        keep_from = self._next - _CTX - self._base
        if keep_from > 0:
            self._S = self._S[keep_from:]
            self._base += keep_from
        return out
