"""Акустическая модель GMM-HMM: фонема = 3 излучающих состояния слева направо, в каждом — смесь
диагональных гауссиан. Тишина `sil` устроена так же. Хранится в формате HTK (hmmdefs), см. htk_hmm.py.

Развязка с декодером: декодер использует только `AcousticScorer.log_likelihoods(frames) -> (n, n_pstates)`.
Чтобы заменить GMM нейросетью, нужно реализовать этот метод (лог-апостериоры / априорные вероятности).
"""
from __future__ import annotations

from typing import List, Protocol

import numpy as np

from .htk_hmm import read_hmmdefs, write_hmmdefs

LOG2PI = float(np.log(2.0 * np.pi))
STATES_PER_PHONE = 3


def logsumexp(a: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(a, axis=axis, keepdims=True)
    return np.squeeze(m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True)), axis=axis)


def comp_loglik(X: np.ndarray, weights: np.ndarray, means: np.ndarray, vars_: np.ndarray) -> np.ndarray:
    """log(w_m N(x | mu_m, diag var_m)): X (T,D), параметры (S,M[,D]) -> (T,S,M)."""
    S, M, D = means.shape
    inv = 1.0 / vars_
    const = np.log(np.maximum(weights, 1e-10)) - 0.5 * (D * LOG2PI + np.log(vars_).sum(-1) + (means ** 2 * inv).sum(-1))
    A, B = (-0.5 * inv).reshape(S * M, D), (means * inv).reshape(S * M, D)
    return ((X * X) @ A.T + X @ B.T + const.reshape(-1)).reshape(X.shape[0], S, M)


class AcousticScorer(Protocol):
    n_pstates: int

    def log_likelihoods(self, feats: np.ndarray) -> np.ndarray:
        """(n, dim) -> (n, n_pstates): log p(x_t | состояние)."""
        ...


class AcousticModel:
    """Состояние с номером p*3+k — k-е излучающее состояние фонемы p."""

    def __init__(self, phones: List[str], dim: int, n_mix: int = 1):
        self.phones = list(phones)
        S = len(phones) * STATES_PER_PHONE
        self.dim = dim
        self.weights = np.full((S, n_mix), 1.0 / n_mix)
        self.means = np.zeros((S, n_mix, dim))
        self.vars = np.ones((S, n_mix, dim))
        self.trans_self = np.full(S, 0.6)         # вероятность петли; переход вперёд = 1 - петля

    n_pstates = property(lambda self: len(self.phones) * STATES_PER_PHONE)
    n_mix = property(lambda self: self.weights.shape[1])
    sil_id = property(lambda self: self.phones.index("sil"))
    phone_to_id = property(lambda self: {p: i for i, p in enumerate(self.phones)})

    def init_flat(self, mean: np.ndarray, var: np.ndarray) -> None:
        """Плоский старт: все состояния — одна гауссиана с глобальным средним/дисперсией."""
        self.weights = np.ones((self.n_pstates, 1))
        self.means = np.tile(mean, (self.n_pstates, 1, 1))
        self.vars = np.tile(var, (self.n_pstates, 1, 1))

    def split_mixtures(self, shift: float = 0.2) -> None:
        """Удвоить число гауссиан: средние сдвигаются на ±shift·σ."""
        sd = np.sqrt(self.vars)
        self.means = np.concatenate([self.means - shift * sd, self.means + shift * sd], axis=1)
        self.vars = np.concatenate([self.vars, self.vars], axis=1)
        self.weights = np.concatenate([self.weights, self.weights], axis=1) / 2.0

    def save(self, path: str) -> None:
        write_hmmdefs(path, self.phones, self.weights, self.means, self.vars, self.trans_self)

    @classmethod
    def load(cls, path: str) -> "AcousticModel":
        phones, w, mu, vr, ts, _ = read_hmmdefs(path)
        m = cls(phones, mu.shape[2], mu.shape[1])
        m.weights, m.means, m.vars, m.trans_self = w, mu, vr, ts
        return m

    def scorer(self) -> "GMMScorer":
        return GMMScorer(self)


class GMMScorer:
    """Быстрая оценка log p(x|состояние) для всех состояний сразу (предвычисленные матрицы, float32)."""

    def __init__(self, model: AcousticModel):
        S, M, D = model.means.shape
        self.n_pstates, self.n_mix = S, M
        inv = 1.0 / model.vars
        const = np.log(np.maximum(model.weights, 1e-10)) - 0.5 * (
            D * LOG2PI + np.log(model.vars).sum(-1) + (model.means ** 2 * inv).sum(-1))
        self._A = (-0.5 * inv).reshape(S * M, D).T.astype(np.float32)
        self._B = (model.means * inv).reshape(S * M, D).T.astype(np.float32)
        self._c = const.reshape(-1).astype(np.float32)

    def log_likelihoods(self, feats: np.ndarray) -> np.ndarray:
        X = np.asarray(feats, dtype=np.float32)
        ll = (X * X) @ self._A + X @ self._B + self._c
        return logsumexp(ll.reshape(X.shape[0], self.n_pstates, self.n_mix), axis=2)
