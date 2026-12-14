"""Bounded parallel extraction with a shared causal frontend."""
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path
import random
from typing import List

import numpy as np

from ruasr.audio.io import load_audio
from ruasr.config import FeatureConfig
from ruasr.features.frontend import FeatureExtractor
from ruasr.storage.feature_store import FeatureStore, source_key, write_store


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
    u, cfg, prior = args
    return u.id, FeatureExtractor(cfg, prior).extract(load_audio(u.wav, cfg.sample_rate))


def _extract(utts, jobs, cfg, prior):
    tasks = ((u, cfg, prior) for u in utts)
    if jobs <= 1:
        yield from map(_one, tasks)
    else:
        with ProcessPoolExecutor(jobs) as pool:
            while batch := list(islice(tasks, 2 * jobs)):
                yield from pool.map(_one, batch)


def extract_features(utts, out_dir, cfg, jobs=1, log=print, shard_mib=256, trust_cache=False):
    if (Path(out_dir) / "manifest.json").exists():
        store = FeatureStore.for_rows(out_dir,utts,cfg,trust_cache)
        log("Using verified feature cache")
    else:
        prior = estimate_cmn_prior([u.wav for u in utts], cfg)
        rows = _extract(utts, jobs, cfg, prior)
        store = write_store(out_dir, rows, cfg, prior, source_key(utts), shard_mib,
                            layout=source_key(utts,ignore_mtime=True))
    log(f"Features: {len(store.refs)} utterances, {sum(r.frames for r in store.refs.values())} frames")
    return store.prior
