import json
from collections import Counter
from pathlib import Path
import numpy as np
from ruasr.phonetics.g2p import normalize_text, g2p_word
from ruasr.runtime.model import ASRModel

OUT = Path("experiments/E05")
MODELS = {"E01": "models/mono_v1", "E02": "models/tri_v1",
          "Golos100": "models/E04_Golos100_tri"}


def model(name):
    return ASRModel.load(MODELS[name])


def dump(value, path=None):
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False,
                      default=lambda x: x.item())
    if path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf8")
    else:
        print(text)


def phones(text):
    result = []
    for word in normalize_text(text):
        pron = g2p_word(word)
        if not pron:
            raise ValueError(f"No automatic G2P for {word!r}. Supply a manual phone reference.")
        result.extend(pron)
    return result


def emissions(m, samples):
    # Use exactly the live batching policy, including final flush.
    rec = m.recognizer()
    blocks = []
    rec.decoder.advance = lambda e: blocks.append(e.copy())
    rec.accept_waveform(samples)
    rec.finalize()
    return np.concatenate(blocks).astype(float)


def errors(ref, hyp):
    n, m = len(ref), len(hyp)
    d = [[0]*(m+1) for _ in range(n+1)]
    for i in range(n+1):
        for j in range(m+1):
            d[i][j] = i+j if not i or not j else min(
                d[i-1][j-1]+(ref[i-1] != hyp[j-1]), d[i-1][j]+1, d[i][j-1]+1)
    i, j = n, m
    matrix = Counter()
    s = ins = delete = 0
    while i or j:
        if i and j and d[i][j] == d[i-1][j-1]+(ref[i-1] != hyp[j-1]):
            i, j = i-1, j-1
            a, b = ref[i], hyp[j]
            s += a != b
        elif i and d[i][j] == d[i-1][j]+1:
            i -= 1
            a, b = ref[i], "∅"
            delete += 1
        else:
            j -= 1
            a, b = "∅", hyp[j]
            ins += 1
        matrix[a+"→"+b] += 1
    return dict(S=s, I=ins, D=delete, N=n, PER=(s+ins+delete)/max(n, 1), confusion=dict(matrix))


def summary(rows):
    counts = {k: sum(r[k] for r in rows) for k in ("S", "I", "D", "N")}
    matrix = Counter()
    for r in rows:
        matrix.update(r["confusion"])
    return dict(**counts, PER=sum(counts[k] for k in "SID")/max(1, counts["N"]),
                confusion=dict(matrix.most_common()))
