"""State-run verification and streaming sufficient statistics."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
from ruasr.storage.alignment import read_alignment


@dataclass
class Moments:
    occ: np.ndarray
    sums: np.ndarray
    sumsq: np.ndarray

    @classmethod
    def zeros(cls, n, dim):
        return cls(np.zeros((n, 3)), np.zeros((n, 3, dim)), np.zeros((n, 3, dim)))

    def add(self, other):
        self.occ += other.occ
        self.sums += other.sums
        self.sumsq += other.sumsq

    def validate(self, n, dim):
        if (self.occ.shape != (n, 3) or self.sums.shape != (n, 3, dim)
                or self.sumsq.shape != self.sums.shape or (self.occ < 0).any()
                or (self.sumsq < 0).any() or not self.occ.sum()
                or any(x.dtype != np.float64 or not np.isfinite(x).all()
                       for x in (self.occ, self.sums, self.sumsq))):
            raise ValueError("invalid sufficient statistics")


def state_runs(path, words, expected_hmm, pdf_ids, sil):
    """Match every lexical occurrence to its three emitting runs.

    words contains target HMM IDs. expected_hmm maps those IDs to source HMMs.
    For final alignments the mapping is identity.
    """
    if path.ndim != 2 or path.shape[1] != 4 or not len(path) or path.dtype != np.int32:
        raise ValueError("invalid frame path")
    start = np.flatnonzero(np.r_[True, (path[1:] != path[:-1]).any(axis=1)])
    states = path[start]
    if len(states) % 3 or not np.array_equal(states[:, 1], np.arange(len(states)) % 3):
        raise ValueError("skipped state or incomplete phone")
    groups = states.reshape(-1, 3, 4)
    target = []
    pos = 0
    for wi, word in enumerate([*words, []]):
        if pos < len(groups) and groups[pos, 0, 3] == -1:
            target.append((sil, -1))
            pos += 1
        target.extend((h, wi) for h in word)
        pos += len(word)
    if pos != len(groups):
        raise ValueError("wrong number of phones or pauses")
    hmm, word = np.asarray(target, dtype=np.int32).T
    source = expected_hmm[hmm]
    if ((groups[:, :, 0] != source[:, None]).any() or (groups[:, :, 3] != word[:, None]).any()
            or not np.array_equal(groups[:, :, 2], pdf_ids[source])):
        raise ValueError("alignment disagrees with pronunciation, word boundary or PDF")
    return start, hmm


def _accumulate(args):
    rows, mapping, pdf_ids, sil, dim = args
    result = Moments.zeros(len(mapping), dim)
    cache = {}
    for uid, ref, filename, words in rows:
        path = read_alignment(filename)
        try:
            if len(path) != ref.frames:
                raise ValueError("frame count mismatch")
            start, hmm = state_runs(path, words, mapping, pdf_ids, sil)
        except ValueError as exc:
            raise ValueError(f"{uid}: {exc}") from exc
        x = ref.read(cache).astype(np.float64)
        np.add.at(result.occ, hmm, np.diff(np.r_[start, len(x)]).reshape(-1, 3))
        for array, data in ((result.sums, x), (result.sumsq, x * x)):
            np.add.at(array, hmm, np.add.reduceat(data, start, axis=0).reshape(-1, 3, dim))
    return result


def accumulate(rows, mapping, pdf_ids, sil, dim, jobs=1):
    if jobs < 1 or not rows:
        raise ValueError("expected data and positive job count")
    width = (len(rows) + jobs - 1) // jobs
    args = [(rows[i:i + width], mapping, pdf_ids, sil, dim) for i in range(0, len(rows), width)]
    if jobs == 1:
        result = _accumulate(args[0])
    else:
        result = Moments.zeros(len(mapping), dim)
        with ProcessPoolExecutor(jobs) as pool:
            for part in pool.map(_accumulate, args):
                result.add(part)
    result.validate(len(mapping), dim)
    if result.occ.sum() != sum(row[1].frames for row in rows):
        raise ValueError("lost frames")
    return result
