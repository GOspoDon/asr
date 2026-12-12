"""Sparse forced alignment. Entry and exit are folded into emitting arcs."""
from dataclasses import dataclass

import numpy as np

from ruasr.acoustic.gmm import STATES_PER_PHONE
from ruasr.acoustic.hmm import HMMBank


@dataclass
class UttGraph:
    hmm: np.ndarray
    word: np.ndarray
    pid: np.ndarray           # PDF per node
    tid: np.ndarray           # matrix ID * S + emitting position
    src: np.ndarray
    dst: np.ndarray
    lp: np.ndarray
    init_lp: np.ndarray
    final_lp: np.ndarray
    mandatory: np.ndarray
    preferred: np.ndarray    # include edge pauses for flat start when possible

    @property
    def n_min_frames(self):
        return len(self.mandatory)


def build_graph(words, sil_id, trans_self, sil_prob):
    return compile_graph(words, sil_id, HMMBank.monophone(trans_self, STATES_PER_PHONE), sil_prob)


def compile_graph(words, sil_id, bank, sil_prob):
    """One Bernoulli pause choice at each boundary, including both ends."""
    if not words or any(not w for w in words) or not 0 <= sil_prob <= 1:
        raise ValueError("expected nonempty words and silence probability in [0,1]")
    phones, optional, word_ids = [], [], []
    for wi, word in enumerate([*words, []]):
        if sil_prob:
            phones.append(sil_id)
            word_ids.append(-1)
            optional.append(sil_prob < 1)
        phones.extend(word)
        word_ids.extend([wi] * len(word))
        optional.extend([False] * len(word))
    h = np.asarray(phones)
    if h.dtype.kind not in "iu" or h.min() < 0 or h.max() >= len(bank.pdf_ids):
        raise ValueError("unknown HMM")
    s = bank.pdf_ids.shape[1]
    pid = bank.pdf_ids[h].ravel()
    matrices = bank.transition_ids[h]
    tid = (matrices[:, None] * s + np.arange(s, dtype=np.int32)).ravel()
    n = len(pid)
    with np.errstate(divide="ignore"):
        a = np.log(bank.transitions[matrices])
    k = np.arange(1, s + 1)
    loops = a[:, k, k].ravel()
    forward = a[:, k, k + 1].ravel()
    init = np.full(n, -np.inf)
    final = np.full(n, -np.inf)
    src, dst, lp = list(range(n)), list(range(n)), list(loops)

    def connect(i, j, weight):
        if j == n:
            final[i] = weight
            return
        if j % s == 0:
            weight += a[j // s, 0, 1]
        if i == -1:
            init[j] = weight
        else:
            src.append(i)
            dst.append(j)
            lp.append(weight)

    for j in range(n + 1):
        weight = forward[j - 1] if j else 0.
        if j < n and j % s == 0 and optional[j // s]:
            connect(j - 1, j, weight + np.log(sil_prob))
            connect(j - 1, j + s, weight + np.log1p(-sil_prob))
        else:
            connect(j - 1, j, weight)
    required = ~np.repeat(optional, s)
    mandatory = np.flatnonzero(required).astype(np.int32)
    required[:s] = required[-s:] = True
    return UttGraph(np.repeat(h.astype(np.int32), s), np.repeat(np.array(word_ids, np.int32), s),
                    pid, tid, np.array(src, np.int32), np.array(dst, np.int32), np.array(lp),
                    init, final, mandatory, np.flatnonzero(required).astype(np.int32))


def uniform_path(g, T):
    """Return a legal flat-start path or None if no complete path exists."""
    if T < g.n_min_frames:
        return None
    states = g.preferred if T >= len(g.preferred) else g.mandatory
    path = states[np.arange(T) * len(states) // T]
    if np.isfinite(g.lp).all() and np.isfinite(g.final_lp[path[-1]]):
        return path
    # Zero loops or blocked forward arcs can invalidate uniform durations.
    return viterbi(g, np.zeros((T, len(g.pid))))[0]


def _check(g, emit):
    x = np.asarray(emit, dtype=float)
    if x.ndim != 2 or x.shape[1] != len(g.pid) or np.isnan(x).any() or np.isposinf(x).any():
        raise ValueError("expected [frames,nodes] log likelihoods")
    return x


def viterbi(g, emit):
    x = _check(g, emit)
    T, n = x.shape
    if T < g.n_min_frames:
        return None, -np.inf
    delta = g.init_lp + x[0]
    bp = np.empty((T, n), dtype=np.int32)
    for t in range(1, T):
        cand = delta[g.src] + g.lp
        best = np.full(n, -np.inf)
        np.maximum.at(best, g.dst, cand)
        take = cand == best[g.dst]
        bp[t, g.dst[take]] = g.src[take]
        delta = best + x[t]
    fin = delta + g.final_lp
    if not np.isfinite(fin.max()):
        return None, -np.inf
    path = np.empty(T, dtype=np.int32)
    path[-1] = fin.argmax()
    for t in range(T - 1, 0, -1):
        path[t - 1] = bp[t, path[t]]
    return path, float(fin.max())


def forward_backward(g, emit):
    """Return log Z, gamma[T,N], xi[T-1,A] in graph arc order.

    Final exit counts are gamma[-1]. Impossible observations have zero mass.
    """
    x = _check(g, emit)
    T, n = x.shape
    xi = np.zeros((max(T - 1, 0), len(g.src)))
    if T < g.n_min_frames:
        return -np.inf, np.zeros_like(x), xi
    alpha = np.full_like(x, -np.inf)
    alpha[0] = g.init_lp + x[0]
    for t in range(1, T):
        np.logaddexp.at(alpha[t], g.dst, alpha[t - 1, g.src] + g.lp)
        alpha[t] += x[t]
    z = np.logaddexp.reduce(alpha[-1] + g.final_lp)
    if not np.isfinite(z):
        return -np.inf, np.zeros_like(x), xi
    beta = g.final_lp
    gamma = np.empty_like(x)
    gamma[-1] = np.exp(alpha[-1] + beta - z)
    for t in range(T - 2, -1, -1):
        tail = g.lp + (x[t + 1] + beta)[g.dst]
        xi[t] = np.exp(alpha[t, g.src] + tail - z)
        beta = np.full(n, -np.inf)
        np.logaddexp.at(beta, g.src, tail)
        gamma[t] = np.exp(alpha[t] + beta - z)
    return float(z), gamma, xi
