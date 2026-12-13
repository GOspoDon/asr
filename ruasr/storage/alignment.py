"""Read individual legacy files or indexed slices of alignment shards."""
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=1)
def _mapped(path):
    return np.load(path, mmap_mode="r", allow_pickle=False)


def reference(folder, name, frames):
    file, sep, offset = name.partition("@")
    if not file.endswith(".npy") or (folder / file).name != file or "/" in file or "\\" in file:
        raise ValueError(name)
    if not sep:
        return folder / file
    if not offset.isdecimal():
        raise ValueError(name)
    return folder / file, int(offset), frames


def read_alignment(ref):
    if not isinstance(ref, tuple):
        return np.load(ref, allow_pickle=False)
    path, offset, count = ref
    a = _mapped(path)[offset:offset + count]
    if a.shape != (count, 4) or a.dtype != np.int32:
        raise ValueError(path)
    return a
