"""Shared frontend contract for caches, snapshots and inference."""
import hashlib
import json

import numpy as np

from ruasr.config import FeatureConfig, to_dict

ORDER = "static,delta,delta2:c1..cN-1,c0"


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def frontend(cfg, prior):
    if (not np.isfinite(list(to_dict(cfg).values())).all()
            or any(type(x) is not int or x <= 0 for x in
                   (cfg.n_fft, cfg.sample_rate, cfg.n_ceps, cfg.n_mels))
            or not 0 < cfg.frame_shift_ms <= cfg.frame_length_ms
            or not 0 <= cfg.low_freq < cfg.high_freq <= cfg.sample_rate / 2
            or cfg.cmn_window < 0 or cfg.cmn_prior_weight < 0):
        raise ValueError("invalid frontend parameters")
    prior = np.asarray(prior, dtype=float)
    if prior.shape != (cfg.n_ceps,) or not np.isfinite(prior).all():
        raise ValueError("invalid CMN prior")
    return dict(features=to_dict(cfg), order=ORDER, cmn_prior=prior.tolist())


def parse_frontend(data):
    cfg = FeatureConfig(**data["features"])
    if data != frontend(cfg, data["cmn_prior"]):
        raise ValueError("incompatible frontend")
    return cfg, np.asarray(data["cmn_prior"], dtype=float)
