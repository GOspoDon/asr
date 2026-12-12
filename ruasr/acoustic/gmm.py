"""Diagonal Gaussian mixtures indexed by PDF, with independent HMM mappings."""
from __future__ import annotations

from typing import List, Protocol

import numpy as np

from .hmm import HMMBank

LOG2PI = float(np.log(2.0 * np.pi))
STATES_PER_PHONE = 3


def logsumexp(a: np.ndarray, axis: int = -1) -> np.ndarray:
    return np.logaddexp.reduce(a, axis=axis)


def _coefficients(weights, means, vars_):
    S, M, D = means.shape
    inv = 1.0 / vars_
    const = np.log(np.maximum(weights, 1e-10)) - 0.5 * (D * LOG2PI + np.log(vars_).sum(-1) + (means ** 2 * inv).sum(-1))
    A, B = (-0.5 * inv).reshape(S * M, D), (means * inv).reshape(S * M, D)
    return A.T, B.T, const.reshape(-1)


def _components(X, A, B, const, shape):
    return ((X * X) @ A + X @ B + const).reshape(len(X), *shape)


def comp_loglik(X, weights, means, vars_):
    """Weighted component log densities [frames, PDFs, mixtures]."""
    return _components(X, *_coefficients(weights, means, vars_), weights.shape)


class AcousticScorer(Protocol):
    n_pstates: int

    def log_likelihoods(self, feats: np.ndarray) -> np.ndarray:
        """(n, dim) -> (n, n_pstates): log p(x_t | состояние)."""
        ...


class AcousticModel:
    """Default initialization creates a monophone inventory."""
    def __init__(self, phones: List[str], dim: int, n_mix: int = 1):
        self.phones = list(phones)
        S = len(phones) * STATES_PER_PHONE
        self.dim = dim
        self.weights = np.full((S, n_mix), 1.0 / n_mix)
        self.means = np.zeros((S, n_mix, dim))
        self.vars = np.ones((S, n_mix, dim))
        self.bank = HMMBank.monophone(np.full(S, 0.6))
        self.contexts = np.full((len(phones), 3), -1, np.int32)
        self.contexts[:, 1] = np.arange(len(phones))

    @property
    def trans_self(self):
        return self.bank.transitions[:, 1:-1, 1:-1].diagonal(axis1=1, axis2=2).flatten()

    @trans_self.setter
    def trans_self(self, loops):
        bank = self.bank
        a = HMMBank.monophone(loops, bank.pdf_ids.shape[1]).transitions
        self.bank = HMMBank(bank.pdf_ids, bank.transition_ids, a)

    n_pstates = property(lambda self: len(self.weights))
    n_mix = property(lambda self: self.weights.shape[1])
    sil_id = property(lambda self: self.phones.index("sil"))
    phone_to_id = property(lambda self: {p: i for i, p in enumerate(self.phones)})

    @property
    def sil_hmm_id(self):
        target = (-1, self.sil_id, -1)
        ids = np.flatnonzero((self.contexts == target).all(1))
        if len(ids) != 1:
            raise ValueError("expected one context-independent silence HMM")
        return int(ids[0])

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

    def scorer(self) -> "GMMScorer":
        return GMMScorer(self)


class GMMScorer:
    """Быстрая оценка log p(x|состояние) для всех состояний сразу (предвычисленные матрицы, float32)."""

    def __init__(self, model: AcousticModel):
        S, M, D = model.means.shape
        self.n_pstates, self.n_mix = S, M
        self.coefficients = tuple(x.astype(np.float32) for x in
                                  _coefficients(model.weights, model.means, model.vars))

    def log_likelihoods(self, feats: np.ndarray) -> np.ndarray:
        X = np.asarray(feats, dtype=np.float32)
        ll = _components(X, *self.coefficients, (self.n_pstates, self.n_mix))
        return logsumexp(ll, axis=2)
