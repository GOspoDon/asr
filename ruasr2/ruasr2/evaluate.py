"""Dataset IO and diagnostics. No reference recognizer is imported here."""

import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf


def audio(path):
    x, sr = sf.read(path, dtype="float32")
    if sr != 16000 or x.ndim != 1:
        raise ValueError("expected mono 16 kHz WAV")
    return np.clip(np.rint(x * 32768), -32768, 32767).astype("<i2")


def table(path):
    rows = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        key, value = line.split(maxsplit=1)
        if key in rows:
            raise ValueError(f"duplicate {key} in {path}")
        rows[key] = value.strip()
    if not rows:
        raise ValueError(f"empty table {path}")
    return rows


def corpus(folder):
    folder = Path(folder)
    paths, refs = table(folder / "wav.scp"), table(folder / "text")
    if paths.keys() != refs.keys():
        raise ValueError("wav.scp/text IDs differ")
    if (folder / "utt2spk").exists() and table(
        folder / "utt2spk"
    ).keys() != refs.keys():
        raise ValueError("utt2spk IDs differ")
    return [(key, refs[key], folder / path) for key, path in paths.items()]


def dataset(folder):
    for key, ref, path in corpus(folder):
        yield key, ref, audio(path)


def edits(ref, hyp):
    row = [(j, 0, 0, j) for j in range(len(hyp) + 1)]
    for i, a in enumerate(ref):
        prev, row = row, [(i + 1, 0, i + 1, 0)]
        for j, b in enumerate(hyp):
            if a == b:
                row.append(prev[j])
                continue
            choices = (prev[j], prev[j + 1], row[-1])
            k = min(range(3), key=lambda k: choices[k][0])
            r = list(choices[k])
            r[0] += 1
            r[k + 1] += 1
            row.append(tuple(r))
    return row[-1]


def summary(rows):
    words = chars = seconds = elapsed = singles = exact = 0
    errors = np.zeros(4, int)
    char_errors = 0
    delays = []
    for r in rows:
        a, b = [
            " ".join(r[k].lower().replace("ё", "е").split()) for k in ("ref", "hyp")
        ]
        errors += edits(a.split(), b.split())
        char_errors += edits(a, b)[0]
        words += len(a.split())
        chars += len(a)
        seconds += r["seconds"]
        elapsed += r["elapsed"]
        if r["partial"] is not None:
            delays.append(r["partial"])
        if len(a.split()) == 1:
            singles += 1
            exact += int(a == b)
    print(
        "N",
        len(rows),
        "WER CER",
        round(100 * errors[0] / words, 2),
        round(100 * char_errors / chars, 2),
        "SDI",
        *errors[1:],
        "exact",
        exact,
        singles,
        "RTF",
        round(elapsed / seconds, 3),
        "partial audio s",
        np.median(delays) if delays else None,
        "count",
        len(delays),
        flush=True,
    )


def evaluate(model, folder, out=None):
    from . import Stream

    path = Path(folder) / "phones"
    refs = table(path) if path.exists() else {}
    if refs:
        if refs.keys() != table(Path(folder) / "text").keys():
            raise ValueError("phones/text IDs differ")
        allowed = set(model.manifest["phones"][1:]) - {"sil"}
        unknown = {p for line in refs.values() for p in line.split()} - allowed
        if unknown:
            raise ValueError(f"unknown reference phones: {sorted(unknown)}")
    stream = Stream(model, False, bool(refs))
    pe = pn = 0
    rows = []
    for key, ref, x in dataset(folder):
        start = time.perf_counter()
        first = None
        for i in range(0, len(x), 1600):
            stream.accept(x[i : i + 1600])
            if first is None and stream.partial():
                first = min(i + 1600, len(x)) / 16000
        hyp = stream.flush()
        rows.append(
            {
                "key": key,
                "ref": ref,
                "hyp": hyp,
                "seconds": len(x) / 16000,
                "elapsed": time.perf_counter() - start,
                "partial": first,
            }
        )
        if refs:
            truth = refs[key].split()
            pe += edits(truth, stream.last_phones)[0]
            pn += len(truth)
            rows[-1]["phones"] = stream.last_phones
    if pn:
        print("PER", round(100 * pe / pn, 2))
    if out:
        Path(out).write_text(json.dumps(rows, ensure_ascii=False), encoding="utf8")
    summary(rows)
