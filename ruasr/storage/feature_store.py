"""Immutable NPY shards. Only a complete directory is published."""
import hashlib
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ruasr.config import digest, load_json, save_json
from .manifest import frontend, parse_frontend

VERSION = 1
HEADER = "utt_id\tshard_id\toffset\tnum_frames"


def source_key(utts):
    h = hashlib.sha256()
    from ruasr.audio.archive import location
    archives = {}
    for u in utts:
        path, offset, size = location(u.wav)
        if offset is None:
            path = path.resolve()
            stat = path.stat()
        else:
            if path not in archives:
                archives[path] = path.stat()
            stat = archives[path]
            if offset + size > stat.st_size:
                raise ValueError(u.wav)
            path = u.wav
        h.update(digest([u.id, str(path), stat.st_size, stat.st_mtime_ns]).encode())
    return h.hexdigest()


def shard(root, i):
    return root / f"shard_{i:05d}.npy"


@dataclass(frozen=True)
class FeatureRef:
    path: Path
    offset: np.int64
    frames: int

    def read(self, cache=None):
        # A caller may retain the most recent shard for one sequential pass.
        if cache is None:
            cache = {}
        if self.path not in cache:
            cache.clear()
            cache[self.path] = np.load(self.path, mmap_mode="r", allow_pickle=False)
        return cache[self.path][self.offset:self.offset + self.frames]


class FeatureStore:
    def __init__(self, root, source=None, cfg=None):
        root = Path(root).resolve()
        manifest = load_json(root / "manifest.json")
        data = load_json(root / "frontend.json")
        self.cfg, self.prior = parse_frontend(data)
        if (manifest["version"] != VERSION or manifest["frontend_sha256"] != digest(data)
                or (source is not None and manifest["source"] != source)
                or (cfg is not None and cfg != self.cfg)):
            raise ValueError("stale or incompatible feature store")
        self.refs = {}
        sizes = manifest["frames"]
        if not sizes:
            raise ValueError("empty store")
        paths = [shard(root, i) for i in range(len(sizes))]
        for i, size in enumerate(sizes):
            a = np.load(shard(root, i), mmap_mode="r", allow_pickle=False)
            if a.shape != (size, self.cfg.feat_dim) or a.dtype != np.float32 or not a.flags.c_contiguous:
                raise ValueError("invalid shard")
            del a
        sid, offset = 0, 0
        checksum = hashlib.sha256()
        with (root / "index.tsv").open("rb") as f:
            if f.readline().decode().rstrip() != HEADER:
                raise ValueError("invalid header")
            for line in f:
                checksum.update(line)
                uid, *fields = line.decode().rstrip("\r\n").split("\t")
                i, start, n = map(int, fields)
                if (not uid or uid in self.refs or sid >= len(sizes) or i != sid
                        or start != offset or n <= 0 or start + n > sizes[i]):
                    raise ValueError("invalid index row")
                self.refs[uid] = FeatureRef(paths[i], np.int64(start), n)
                offset += n
                if offset == sizes[i]:
                    sid, offset = sid + 1, 0
        if sid != len(sizes) or checksum.hexdigest() != manifest["index_sha256"]:
            raise ValueError("incomplete or modified index")

    def __getitem__(self, uid):
        return self.refs[uid].read()

    def __iter__(self):
        cache = {}
        for uid, ref in self.refs.items():
            yield uid, ref.read(cache)

    def batches(self, size):
        if size < 1:
            raise ValueError("invalid batch size")
        batch = []
        for item in self:
            batch.append(item)
            if len(batch) == size:
                yield batch
                batch = []
        if batch:
            yield batch


def write_store(root, rows, cfg, prior, source, shard_mib=256):
    root = Path(root).resolve()
    root.parent.mkdir(parents=True, exist_ok=True)
    limit = int(shard_mib * 2**20)
    if limit <= 0:
        raise ValueError("invalid shard size")
    data = frontend(cfg, prior)
    with TemporaryDirectory(dir=root.parent) as tmp:
        stage = Path(tmp) / "store"
        stage.mkdir()
        save_json(stage / "frontend.json", data)
        sizes, pending = [], []
        checksum = hashlib.sha256()

        def flush():
            out = np.lib.format.open_memmap(shard(stage, len(sizes)), mode="w+",
                                            dtype=np.float32, shape=(count, cfg.feat_dim))
            start = 0
            for block in pending:
                out[start:start + len(block)] = block
                start += len(block)
            out.flush()
            sizes.append(count)
            pending.clear()

        count = 0
        with (stage / "index.tsv").open("wb") as f:
            f.write((HEADER + "\n").encode())
            for uid, x in rows:
                if (x.ndim != 2 or x.shape[1] != cfg.feat_dim or not len(x)
                        or not np.isfinite(x).all() or any(c.isspace() for c in uid)):
                    raise ValueError(f"invalid features for {uid}")
                if count and (count + len(x)) * cfg.feat_dim * 4 > limit:
                    flush()
                    count = 0
                line = f"{uid}\t{len(sizes)}\t{count}\t{len(x)}\n".encode()
                checksum.update(line)
                f.write(line)
                pending.append(np.asarray(x, dtype=np.float32))
                count += len(x)
            if pending:
                flush()
        save_json(stage / "manifest.json", dict(version=VERSION, source=source, frames=sizes,
                  frontend_sha256=digest(data), index_sha256=checksum.hexdigest()))
        FeatureStore(stage, source, cfg)
        if root.is_dir() and not any(root.iterdir()):
            root.rmdir()
        stage.rename(root)
    return FeatureStore(root, source, cfg)
