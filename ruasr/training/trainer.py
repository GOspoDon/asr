"""CPU GMM-HMM training on indexed frame sequences."""
from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from collections import deque

import numpy as np

from ruasr.acoustic.gmm import AcousticModel, comp_loglik, logsumexp
from ruasr.training.alignment import compile_graph, forward_backward, uniform_path, viterbi
from ruasr.config import TrainConfig, from_dict, to_dict


class Stats:
    def __init__(self, S: int, M: int, D: int, rows=None):
        self.occ, self.sx, self.sxx = np.zeros((S, M)), np.zeros((S, M, D)), np.zeros((S, M, D))
        self.n_self, self.n_fwd = np.zeros(rows or S), np.zeros(rows or S)
        self.score, self.frames, self.utts, self.failed = 0.0, 0, 0, 0

    def add(self, o: "Stats") -> None:
        for name in ("occ", "sx", "sxx", "n_self", "n_fwd"):
            getattr(self, name).__iadd__(getattr(o, name))
        self.score += o.score
        self.frames += o.frames
        self.utts += o.utts
        self.failed += o.failed


def accumulate_bw(X, g, uniq, inv, comp, st):
    """Pool state posteriors by PDF and arc counts by transition row."""
    scores = logsumexp(comp, axis=2)
    z, gamma, xi = forward_backward(g, scores[:, inv])
    if not np.isfinite(z):
        st.failed += 1
        return
    pooled = np.zeros_like(scores)
    np.add.at(pooled.T, inv, gamma.T)
    xx = X * X
    for u, pdf in enumerate(uniq):
        active = pooled[:, u] > 0
        if not active.any():
            continue
        post = np.exp(comp[active, u] - scores[active, u, None])
        post *= pooled[active, u, None]
        st.occ[pdf] += post.sum(0)
        st.sx[pdf] += post.T @ X[active]
        st.sxx[pdf] += post.T @ xx[active]
    loops = g.src == g.dst
    counts = xi.sum(0)
    np.add.at(st.n_self, g.tid[g.src[loops]], counts[loops])
    np.add.at(st.n_fwd, g.tid[g.src[~loops]], counts[~loops])
    np.add.at(st.n_fwd, g.tid, gamma[-1])
    st.score += z
    st.frames += len(X)
    st.utts += 1


def _process_utt(X, words, m, cfg: TrainConfig, st: Stats, uniform: bool) -> None:
    T = len(X)
    g = compile_graph(words, m["sil_id"], m["bank"], cfg.sil_prob)
    if T < g.n_min_frames:
        st.failed += 1
        return
    uniq, inv = np.unique(g.pid, return_inverse=True)
    comp = comp_loglik(X, m["weights"][uniq], m["means"][uniq], m["vars"][uniq])      # (T, U, M)
    if not uniform and cfg.algorithm == "baum-welch":
        return accumulate_bw(X, g, uniq, inv, comp, st)
    if uniform:
        path, score = uniform_path(g, T), 0.0
    else:
        path, score = viterbi(g, logsumexp(comp, axis=2)[:, inv])
    if path is None:
        st.failed += 1
        return
    u_path = inv[path]
    cl = comp[np.arange(T), u_path, :]
    gam = np.exp(cl - logsumexp(cl, axis=1)[:, None])
    for u in np.unique(u_path):
        sel = u_path == u
        gs, xs, p = gam[sel], X[sel], uniq[u]
        st.occ[p] += gs.sum(0)
        st.sx[p] += gs.T @ xs
        st.sxx[p] += gs.T @ (xs * xs)
    gpid = g.tid[path]
    same = path[1:] == path[:-1]
    np.add.at(st.n_self, gpid[:-1][same], 1)
    np.add.at(st.n_fwd, gpid[:-1][~same], 1)
    st.n_fwd[gpid[-1]] += 1
    st.score += score
    st.frames += T
    st.utts += 1


def _worker(args) -> Stats:
    items, m, cfg_d, uniform = args
    cfg = from_dict(TrainConfig, cfg_d)
    S, M, D = m["means"].shape
    st = Stats(S, M, D, len(m["bank"].transitions) * m["bank"].pdf_ids.shape[1])
    cache = {}
    for ref, words in items:
        X = ref.read(cache).astype(np.float64)
        _process_utt(X, words, m, cfg, st, uniform)
    return st


def update_model(model: AcousticModel, st: Stats, cfg: TrainConfig, gvar: np.ndarray) -> None:
    occ = st.occ
    ok = occ > cfg.min_comp_occ
    occ_safe = np.maximum(occ, 1e-10)[..., None]
    mean = np.where(ok[..., None], st.sx / occ_safe, model.means)
    var = np.maximum(st.sxx / occ_safe - mean ** 2, cfg.var_floor_ratio * gvar)
    var = np.where(ok[..., None], var, model.vars)
    w = np.where(ok, occ, np.maximum(occ, 1e-2))
    w = w / w.sum(1, keepdims=True)
    has = (occ.sum(1) >= 1.0)[:, None]                              # состояния без данных не трогаем
    model.means = np.where(has[..., None], mean, model.means)
    model.vars = np.where(has[..., None], var, model.vars)
    model.weights = np.where(has, w, model.weights)
    n = st.n_self + st.n_fwd
    if not np.isfinite(n).all() or (st.n_self < 0).any() or (st.n_fwd < 0).any():
        raise ValueError("invalid transition counts")
    # Fractional BW counts can be smaller than one. Unseen rows retain the prior.
    observed = n > 0 if cfg.algorithm == "baum-welch" else n >= 1
    model.trans_self = np.where(observed, np.clip((st.n_self + .5)/(n + 1.), .05, .95),
                                model.trans_self)
    model.bank.check_reachable()


def train_acoustic(items, phones, dim, cfg, frame_shift_s=0.01, log=print, on_iteration=None,
                   restored=None, flat_only=False):
    """items contains (frame reference, word sequences of HMM IDs)."""
    data = []
    skipped = 0
    for fp, words in items:
        dur = fp.frames * frame_shift_s
        if dur < cfg.min_utt_sec or dur > cfg.max_utt_sec:
            skipped += 1
        else:
            data.append((fp, words))
    if not data:
        raise RuntimeError("Нет подходящих записей для обучения")
    log(f"[обучение] записей: {len(data)} (пропущено по длительности: {skipped})")

    s1, s2, n = np.zeros(dim), np.zeros(dim), 0
    cache = {}
    for fp, _ in data:
        x = fp.read(cache).astype(np.float64)
        s1 += x.sum(0)
        s2 += (x * x).sum(0)
        n += len(x)
    cache.clear()
    gmean = s1 / n
    gvar = np.maximum(s2 / n - gmean ** 2, 1e-4)
    if restored is None:
        model = AcousticModel(phones, dim, 1)
        model.init_flat(gmean, gvar)
        completed = 0
    else:
        model, completed = restored
        if model.phones != phones or model.dim != dim:
            raise ValueError("incompatible restored model")

    def run(uniform: bool) -> Stats:
        S, M, D = model.means.shape
        m = dict(weights=model.weights, means=model.means, vars=model.vars,
                 bank=model.bank, sil_id=model.sil_hmm_id)
        total = Stats(S, M, D, len(m["bank"].transitions) * m["bank"].pdf_ids.shape[1])
        if cfg.n_jobs > 1:
            k = cfg.n_jobs * 4
            # Keep the original strided partition and summation order for exact resume.
            pending = deque()
            for i in range(min(k, len(data))):
                pending.append(ex.submit(_worker, (data[i::k], m, to_dict(cfg), uniform)))
                if len(pending) >= cfg.n_jobs + 1:
                    total.add(pending.popleft().result())
            for future in pending:
                total.add(future.result())
        else:
            total.add(_worker((data, m, to_dict(cfg), uniform)))
        if not np.isfinite(total.score) or not np.isclose(total.occ.sum(), total.frames, rtol=1e-6):
            raise ArithmeticError("invalid likelihood or posterior mass")
        if not total.frames:
            raise RuntimeError("Нет достижимых выравниваний")
        return total

    with (ProcessPoolExecutor(cfg.n_jobs) if cfg.n_jobs > 1 else nullcontext()) as ex:
        if restored is None:
            log("Flat start")
            start = time.monotonic()
            st = run(True)
            update_model(model, st, cfg, gvar)
            if on_iteration:
                on_iteration(model, 0, 0, st, time.monotonic() - start)
        if flat_only:
            return model
        step = 0
        for stage, (n_mix, n_iter) in enumerate(zip(cfg.mixtures, cfg.iters), 1):
            for it in range(n_iter):
                step += 1
                if step <= completed:
                    continue
                while model.n_mix < n_mix:
                    model.split_mixtures()
                if model.n_mix != n_mix:
                    raise ValueError("mixture schedule must increase by powers of two")
                t0 = time.time()
                st = run(False)
                update_model(model, st, cfg, gvar)
                log(f"[обучение] гауссиан/состояние={model.n_mix:<3d} итерация {it + 1}/{n_iter}  "
                    f"ср. логправдоподобие/кадр = {st.score / max(st.frames, 1):8.3f}  записей={st.utts} "
                    f"(сбоев выравнивания: {st.failed})  {time.time() - t0:.0f} с")
                if on_iteration:
                    on_iteration(model, stage, it + 1, st, time.time() - t0)
        return model


def frame_alignments(model, items, sil_prob):
    """Reuse the existing Viterbi path for the optional frame export."""
    cache = {}
    sil = model.sil_hmm_id
    for uid, (ref, words) in items:
        g = compile_graph(words, sil, model.bank, sil_prob)
        ids, inv = np.unique(g.pid, return_inverse=True)
        scores = comp_loglik(ref.read(cache).astype(float), model.weights[ids],
                             model.means[ids], model.vars[ids])
        path, _ = viterbi(g, logsumexp(scores)[:, inv])
        if path is None:
            yield uid, None
        else:
            yield uid, np.column_stack((g.hmm[path], path % model.bank.pdf_ids.shape[1],
                                        g.pid[path], g.word[path]))
