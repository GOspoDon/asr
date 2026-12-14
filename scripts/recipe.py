"""Configuration shared by mono and within-word tied training."""
import json
import os
from pathlib import Path


def recipe(value, tri=False):
    legacy = ({"smoke": "E00", "E02": "E01"} if tri else {"E00": "E00", "E01": "E01"})
    path = Path("configs", legacy[value] + ".json") if value in legacy else Path(value)
    cfg = json.loads(path.read_text(encoding="utf8"))
    for name in ("jobs", "blas_threads"):
        if type(cfg[name]) is not int or cfg[name] < 1:
            raise ValueError(name)
    for section in ("mono", "tri"):
        stage = cfg[section]
        mix, counts = stage["mixtures"], stage["iterations"]
        if (not mix or len(mix) != len(counts) or mix != sorted(mix)
                or any(type(i) is not int or i < 1 for i in mix + counts)
                or any(i & (i - 1) for i in mix)):
            raise ValueError("invalid schedule")
        if Path(cfg["training_lexicon"]).resolve() == (Path(stage["model"]) / "lexicon.txt").resolve():
            raise ValueError("keep training lexicon outside the packed model")
    if cfg["algorithm"] not in ("baum-welch", "viterbi") or min(
            cfg["tri"]["min_child"], cfg["tri"]["max_leaves"]) <= 0:
        raise ValueError("invalid algorithm or tree settings")
    return cfg


def configure_threads(cfg):
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[name] = str(cfg["blas_threads"])
