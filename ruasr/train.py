"""Обучение монофонной GMM-HMM на CPU по готовым признакам HTK (.mfc).

Вход:  список (путь к .mfc, [[фонемы слова 1], [фонемы слова 2], ...]) — 39-мерные векторы из feats.scp.
Выход: AcousticModel (сохраняется как HTK hmmdefs).
Схема (аналог HTK/Kaldi «flat start» + Viterbi-обучение):
  1. Плоский старт: все состояния = глобальное среднее/дисперсия; первая сегментация — равномерная.
  2. Цикл: выравнивание Viterbi (необязательные паузы между словами) -> накопление статистик (кадры,
     закреплённые за состоянием; мягкое распределение по гауссианам) -> переоценка средних, дисперсий,
     весов и вероятностей переходов.
  3. Число гауссиан удваивается по расписанию (1 -> 2 -> 4 -> ...), после каждого удвоения — итерации.
Статистики суммируются между процессами (--jobs).
"""
from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor
from typing import Callable, List, Tuple

import numpy as np

from .acoustic import AcousticModel, comp_loglik, logsumexp
from .align import build_graph, uniform_path, viterbi
from .config import TrainConfig, from_dict, to_dict
from .htk_features import htk_num_frames, read_htk


class Stats:
    def __init__(self, S: int, M: int, D: int):
        self.occ, self.sx, self.sxx = np.zeros((S, M)), np.zeros((S, M, D)), np.zeros((S, M, D))
        self.n_self, self.n_fwd = np.zeros(S), np.zeros(S)
        self.score, self.frames, self.utts, self.failed = 0.0, 0, 0, 0

    def add(self, o: "Stats") -> None:
        for name in ("occ", "sx", "sxx", "n_self", "n_fwd"):
            getattr(self, name).__iadd__(getattr(o, name))
        self.score += o.score
        self.frames += o.frames
        self.utts += o.utts
        self.failed += o.failed


def _process_utt(X, words, m, cfg: TrainConfig, st: Stats, uniform: bool) -> None:
    T = len(X)
    g = build_graph(words, m["sil_id"], m["trans_self"], cfg.sil_prob)
    if T < g.n_min_frames + 2:
        st.failed += 1
        return
    uniq, inv = np.unique(g.pid, return_inverse=True)
    comp = comp_loglik(X, m["weights"][uniq], m["means"][uniq], m["vars"][uniq])      # (T, U, M)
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
    gpid = g.pid[path]
    same = path[1:] == path[:-1]
    np.add.at(st.n_self, gpid[:-1][same], 1)
    np.add.at(st.n_fwd, gpid[:-1][~same], 1)
    st.score += score
    st.frames += T
    st.utts += 1


def _worker(args) -> Stats:
    items, m, cfg_d, uniform = args
    cfg = from_dict(TrainConfig, cfg_d)
    S, M, D = m["means"].shape
    st = Stats(S, M, D)
    for feat_path, words in items:
        X = read_htk(feat_path)[0].astype(np.float64)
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
    model.trans_self = np.where(n >= 1, np.clip((st.n_self + 0.5) / (n + 1.0), 0.05, 0.95), model.trans_self)


def train_acoustic(items: List[Tuple[str, List[List[int]]]], phones: List[str], dim: int, cfg: TrainConfig,
                   out_path: str, frame_shift_s: float = 0.01, log: Callable[[str], None] = print) -> AcousticModel:
    """items: [(путь_к_mfc, [[id фонем слова 1], [id фонем слова 2], ...]), ...]; id — индексы в `phones`."""
    data = []
    skipped = 0
    for fp, words in items:
        dur = htk_num_frames(fp) * frame_shift_s
        if dur < cfg.min_utt_sec or dur > cfg.max_utt_sec:
            skipped += 1
        else:
            data.append((fp, words))
    if not data:
        raise RuntimeError("Нет подходящих записей для обучения")
    log(f"[обучение] записей: {len(data)} (пропущено по длительности: {skipped})")

    s1, s2, n = np.zeros(dim), np.zeros(dim), 0
    for fp, _ in data:
        x = read_htk(fp)[0].astype(np.float64)
        s1 += x.sum(0)
        s2 += (x * x).sum(0)
        n += len(x)
    gmean = s1 / n
    gvar = np.maximum(s2 / n - gmean ** 2, 1e-4)
    model = AcousticModel(phones, dim, 1)
    model.init_flat(gmean, gvar)

    def run(uniform: bool) -> Stats:
        S, M, D = model.means.shape
        m = dict(weights=model.weights, means=model.means, vars=model.vars,
                 trans_self=model.trans_self, sil_id=model.sil_id)
        total = Stats(S, M, D)
        if cfg.n_jobs > 1:
            k = cfg.n_jobs * 4
            jobs = [(data[i::k], m, to_dict(cfg), uniform) for i in range(k) if data[i::k]]
            with ProcessPoolExecutor(cfg.n_jobs) as ex:
                for st in ex.map(_worker, jobs):
                    total.add(st)
        else:
            total.add(_worker((data, m, to_dict(cfg), uniform)))
        return total

    log("[обучение] плоский старт, равномерная сегментация")
    update_model(model, run(True), cfg, gvar)
    for n_mix, n_iter in zip(cfg.mixtures, cfg.iters):
        while model.n_mix < n_mix:
            model.split_mixtures()
        for it in range(n_iter):
            t0 = time.time()
            st = run(False)
            update_model(model, st, cfg, gvar)
            log(f"[обучение] гауссиан/состояние={model.n_mix:<3d} итерация {it + 1}/{n_iter}  "
                f"ср. логправдоподобие/кадр = {st.score / max(st.frames, 1):8.3f}  записей={st.utts} "
                f"(сбоев выравнивания: {st.failed})  {time.time() - t0:.0f} с")
        model.save(out_path)
    return model
