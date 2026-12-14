"""Screen equal-length Opus/WAV pairs using normalized waveform correlation."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
import numpy as np
import soundfile as sf

from ruasr.data.kaldi import load_data_dir
from ruasr.audio.io import resample


def references(dev):
    refs = defaultdict(list)
    for row in load_data_dir(dev, need_text=True):
        x, rate = sf.read(row.wav, dtype="float32")
        x = resample(x, rate, 16000)
        refs[len(x)].append(x)
    return dict(refs)


def similar(x, y):
    n = min(len(x), len(y))
    a, b = x[:n], y[:n]
    return np.dot(a, b) >= .65 * np.linalg.norm(a) * np.linalg.norm(b)


def _init(refs):
    global _refs
    _refs = refs


def _screen(batch):
    hits = []
    for name, length, raw in batch:
        refs = _refs[length]
        with sf.SoundFile(BytesIO(raw)) as f:
            # A quiet prefix is inconclusive, so compare the entire signal.
            x = resample(f.read(int(f.samplerate * .4), dtype="float32"), f.samplerate, 16000)
            if np.linalg.norm(x) > .05 and all(np.linalg.norm(y[:len(x)]) > .05
                                               and not similar(x, y) for y in refs):
                continue
            f.seek(0)
            x = resample(f.read(dtype="float32"), f.samplerate, 16000)
            if any(similar(x, y) for y in refs):
                hits.append(name)
    return hits


def screen(tar, lines, dev, jobs):
    from collections import deque
    refs = references(dev)
    hits, pending, batch = set(), deque(), []
    with ProcessPoolExecutor(jobs, initializer=_init, initargs=(refs,)) as pool, tar.open(
            "rb", buffering=2 << 20) as f:
        for line in lines:
            name, off, size, seconds, key = line.split()
            n = round(float(seconds) * 16000)
            if n not in refs or key == "-":
                continue
            f.seek(int(off))
            batch.append((name, n, f.read(int(size))))
            if len(batch) == 128:
                pending.append(pool.submit(_screen, batch))
                batch = []
                if len(pending) >= jobs * 2:
                    hits.update(pending.popleft().result())
        pending.append(pool.submit(_screen, batch))
        for result in pending:
            hits.update(result.result())
    return hits
