"""Операции над корпусом: извлечение признаков в файлы HTK (.mfc) + feats.scp + frontend.json."""
from __future__ import annotations

import os
import random
from concurrent.futures import ProcessPoolExecutor
from typing import Callable, Dict, List, Tuple

import numpy as np

from .audio import load_audio
from .config import FeatureConfig, from_dict, load_json, save_json, to_dict
from .features import FeatureExtractor
from .htk_features import write_htk
from .kaldi_data import Utt, write_scp


def estimate_cmn_prior(wavs: List[str], cfg: FeatureConfig, n: int = 300, seed: int = 0) -> np.ndarray:
    """Среднее статических c0..c12 по части корпуса — начальное среднее для CMN в начале высказывания."""
    sample = wavs if len(wavs) <= n else random.Random(seed).sample(wavs, n)
    fe = FeatureExtractor(cfg)
    acc, cnt = np.zeros(cfg.n_ceps), 0
    for p in sample:
        s = fe.static_frames(load_audio(p, cfg.sample_rate))
        acc += s.sum(0)
        cnt += len(s)
    return acc / max(cnt, 1)


def _one(args):
    wav, out, cfg_d, prior = args
    cfg = from_dict(FeatureConfig, cfg_d)
    feats = FeatureExtractor(cfg, prior).extract(load_audio(wav, cfg.sample_rate))
    write_htk(out, feats, cfg.frame_shift_ms / 1000.0)
    return len(feats)


def extract_features(utts: List[Utt], out_dir: str, cfg: FeatureConfig, jobs: int = 1,
                     log: Callable[[str], None] = print) -> np.ndarray:
    """Пишет out_dir/<utt-id>.mfc (HTK MFCC_0_D_A_Z), out_dir/feats.scp, out_dir/frontend.json."""
    os.makedirs(out_dir, exist_ok=True)
    log(f"[признаки] оценка начального среднего CMN (cmn_prior) ...")
    prior = estimate_cmn_prior([u.wav for u in utts], cfg)
    tasks, scp = [], {}
    for u in utts:
        path = os.path.join(out_dir, u.id.replace(os.sep, "_").replace(" ", "_") + ".mfc")
        tasks.append((u.wav, path, to_dict(cfg), prior))
        scp[u.id] = path
    log(f"[признаки] извлечение {cfg.feat_dim}-мерных MFCC_0_D_A_Z для {len(tasks)} записей (процессов: {jobs}) ...")
    if jobs > 1:
        with ProcessPoolExecutor(jobs) as ex:
            lens = list(ex.map(_one, tasks, chunksize=8))
    else:
        lens = [_one(t) for t in tasks]
    write_scp(os.path.join(out_dir, "feats.scp"), scp)
    save_json(os.path.join(out_dir, "frontend.json"), {"features": to_dict(cfg), "cmn_prior": prior.tolist()})
    log(f"[признаки] готово: {sum(lens)} кадров ({sum(lens) * cfg.frame_shift_ms / 3.6e6:.2f} ч), список: {out_dir}/feats.scp")
    return prior


def load_frontend(feats_dir: str) -> Tuple[FeatureConfig, np.ndarray]:
    d = load_json(os.path.join(feats_dir, "frontend.json"))
    return from_dict(FeatureConfig, d["features"]), np.array(d["cmn_prior"])
