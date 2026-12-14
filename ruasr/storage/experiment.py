"""Recoverable iteration snapshots. The last published directory is authoritative."""
import hashlib
from functools import lru_cache
import json
import os
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ruasr.config import digest, load_json, save_json, to_dict
from .acoustic_io import load_acoustic, save_acoustic
from .manifest import frontend


def checksum(path):
    with open(path, "rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
        return h.hexdigest()


@lru_cache(maxsize=1024)
def _feature_hash(path, size, modified, inode):
    # Reuse only within this process, across flat/em/align on immutable shards.
    return checksum(path)


def feature_hash(path):
    stat = path.stat()
    return _feature_hash(path.resolve(), stat.st_size, stat.st_mtime_ns, stat.st_ino)


def shard_hashes(feats, trust_cache=False):
    files = sorted(Path(feats).glob("shard_*.npy"))
    shards = load_json(Path(feats)/"manifest.json").get("shards")
    if shards is not None and len(shards)!=len(files):
        raise ValueError("incomplete shard inventory")
    hashes = []
    for i,p in enumerate(files):
        stat = p.stat()
        if trust_cache and shards and shards[i][:2]==[stat.st_size,stat.st_mtime_ns]:
            value = shards[i][2]
        else:
            value = feature_hash(p)
            if shards and value!=shards[i][2]:
                raise ValueError(f"changed feature contents: {p}")
        hashes.append(value)
    return hashes


def identity(data, feats, lexicon, source, phones, yo, *, trust_cache=False):
    hashes = shard_hashes(feats, trust_cache)
    return dict(audio=source, text=checksum(Path(data) / "text"), lexicon=checksum(lexicon),
                features=[checksum(Path(feats) / "manifest.json"), *hashes],
                phones=digest(phones), yo_to_ye=yo)


def peak_rss():
    if os.name == "nt":
        import ctypes as c
        counters = (c.c_size_t * 10)()
        if c.windll.psapi.GetProcessMemoryInfo(c.c_void_p(-1), c.byref(counters), c.sizeof(counters)):
            return counters[1]
    else:
        import resource
        import sys
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def _identity(meta):
    # v2 already published hashes included the original environment.
    if meta["version"] == 2:
        return digest(meta)
    return digest({k:v for k,v in meta.items() if k not in ("numpy","blas_threads")})


def _difference(a,b):
    if isinstance(a,dict) and isinstance(b,dict):
        for k in sorted(a.keys() | b.keys()):
            if k not in a or k not in b:
                return k
            if a[k]!=b[k]:
                sub = _difference(a[k],b[k])
                return k+"."+sub if sub else k
    return ""


class Experiment:
    def __init__(self, path, train_cfg, cfg, prior, source, resume=False):
        self.root = Path(path)
        self.root.mkdir(parents=True, exist_ok=True)
        self.cfg, self.prior, self.training = cfg, prior, train_cfg
        self.step, self.records = -1, []
        self.dir = self.root / "checkpoints"
        self.meta = dict(version=3, training=to_dict(train_cfg), frontend=frontend(cfg, prior),
                         source=source, rng_state=None, numpy=np.__version__,
                         blas_threads=os.getenv("OPENBLAS_NUM_THREADS"))
        config = self.root / "config.json"
        schedule = [(0, 0, 1)]
        for stage, (mix, count) in enumerate(zip(train_cfg.mixtures, train_cfg.iters), 1):
            schedule.extend((stage, i, mix) for i in range(1, count + 1))
        if resume:
            saved = load_json(config)
            if saved.get("version")==2:
                self.meta["version"] = 2
            for key in ("numpy","blas_threads"):
                if saved.get(key)!=self.meta[key]:
                    warnings.warn(f"resume environment changed: {key} {saved.get(key)!r} -> {self.meta[key]!r}")
                    self.meta[key] = saved.get(key)
            if saved != self.meta:
                raise ValueError("resume rejected: changed " + _difference(saved,self.meta))
            for path in sorted(self.dir.glob("[0-9]" * 5)):
                state = load_json(path / "state.json")
                if state["identity"] != _identity(self.meta) or state["step"] != self.step + 1:
                    raise ValueError("inconsistent checkpoint chain")
                pos = (state["stage"], state["iteration"], state["mixtures"])
                if (state["step"] >= len(schedule) or schedule[state["step"]] != pos
                        or path.name != f"{state['step']:05d}"):
                    raise ValueError("invalid checkpoint position")
                self.records.append(state)
                self.step += 1
            if self.meta["version"]==2 and self.step < len(schedule)-1 and train_cfg.algorithm=="baum-welch":
                warnings.warn("resuming pre-E10 BW: remaining updates use smoothed transition counts")
        else:
            reserved = {"preparation"} if isinstance(source, dict) and "tree" in source else set()
            if any(p.name not in reserved for p in self.root.iterdir()):
                raise FileExistsError("choose a new experiment directory or --resume")
            with TemporaryDirectory(dir=self.root.parent) as tmp:
                pending = Path(tmp) / "config.json"
                save_json(pending, self.meta)
                pending.replace(config)
        self.dir.mkdir(exist_ok=True)

    def restore(self):
        if self.step < 0:
            return None
        path = self.dir / f"{self.step:05d}"
        state = self.records[-1]
        model, cfg, prior, _ = load_acoustic(path)
        if (checksum(path / "exact.npz") != state["exact_sha256"]
                or frontend(cfg, prior) != self.meta["frontend"] or model.n_mix != state["mixtures"]):
            raise ValueError("damaged training state")
        with np.load(path / "exact.npz", allow_pickle=False) as z:
            for name, param in (("means", model.means), ("variances", model.vars), ("weights", model.weights)):
                if not np.array_equal(z[name].astype("f4"), param):
                    raise ValueError("checkpoint model and exact state disagree")
            model.means, model.vars, model.weights = z["means"], z["variances"], z["weights"]
            loops = z["loops"]
            if loops.shape!=model.trans_self.shape or not np.allclose(loops,model.trans_self,rtol=0,atol=1e-7):
                raise ValueError("checkpoint transition mismatch")
            model.trans_self = loops
            model.bank.check_reachable()
        self._journal()
        return model, self.step

    def _journal(self):
        tmp = self.root / "training.tmp"
        tmp.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in self.records[1:]),
                       encoding="utf8")
        tmp.replace(self.root / "training.jsonl")

    def checkpoint(self, model, stage, iteration, stats, elapsed):
        step = self.step + 1
        score = stats.score / stats.frames if stage else None
        loops = model.trans_self
        record = dict(step=step, stage=stage, iteration=iteration, mixtures=model.n_mix,
                      identity=_identity(self.meta), seed=self.training.seed, rng_state=None,
                      frames=stats.frames, utterances=stats.utts, failed=stats.failed,
                      score_per_frame=score, seconds=elapsed, peak_parent_bytes=peak_rss(),
                      occupancy=stats.occ.sum(1).tolist(),
                      low_components=np.argwhere(stats.occ <= self.training.min_comp_occ).tolist(),
                      min_variance=float(model.vars.min()),
                      loops=dict(min=float(loops.min()), max=float(loops.max()), mean=float(loops.mean()),
                                 self_count=float(stats.n_self.sum()), forward_count=float(stats.n_fwd.sum())))
        if iteration > 1:
            change = score - self.records[-1]["score_per_frame"]
            record["change"] = change
            if change < -0.01:
                record["warning"] = "likelihood drop within stage"
                print("WARNING", change, record["failed"], record["min_variance"], flush=True)
        if not np.isclose(stats.n_self.sum() + stats.n_fwd.sum(), stats.frames, rtol=1e-6):
            raise ArithmeticError("invalid transition posterior mass")
        self._publish(model, record)

    def initialize_tied(self, model):
        if self.step != -1 or model.n_mix != 1:
            raise ValueError("only a fresh tied model can be initialized")
        self._publish(model, dict(step=0, stage=0, iteration=0, mixtures=1,
                                  identity=_identity(self.meta), initializer="pooled",
                                  seed=self.training.seed, rng_state=None))

    def _publish(self, model, record):
        step = record["step"]
        loops = model.trans_self
        with TemporaryDirectory(dir=self.dir) as tmp:
            d = Path(tmp) / "snapshot"
            save_acoustic(d, model, self.cfg, self.prior)
            np.savez(d / "exact.npz", means=model.means, weights=model.weights,
                     variances=model.vars, loops=loops)
            record["exact_sha256"] = checksum(d / "exact.npz")
            (d / "state.json").write_text(json.dumps(record, allow_nan=False), encoding="utf8")
            d.rename(self.dir / f"{step:05d}")
        self.records.append(record)
        self.step = step
        self._journal()

    def alignments(self, rows):
        path = self.root / "alignments"
        if (path / "index.tsv").exists():
            return
        path.mkdir(exist_ok=True)
        with (path / "index.tmp").open("w", encoding="utf8", newline="") as f:
            f.write("utt_id\tfile\tnum_frames\n")
            batch, offset, shard = [], 0, 0
            for uid, frames in rows:
                if frames is None:
                    f.write(f"{uid}\t-\t0\n")
                    continue
                batch.append(frames.astype(np.int32))
                f.write(f"{uid}\t{shard:06d}.npy@{offset}\t{len(frames)}\n")
                offset += len(frames)
                if offset >= 1_000_000:
                    np.save(path / f"{shard:06d}.npy", np.concatenate(batch))
                    batch.clear()
                    offset = 0
                    shard += 1
            if batch:
                np.save(path / f"{shard:06d}.npy", np.concatenate(batch))
        (path / "index.tmp").replace(path / "index.tsv")
