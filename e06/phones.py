"""Independent E05 phone recognition, with optional common observed tri graph."""
from copy import copy
from collections import Counter
from time import perf_counter

import numpy as np
from e05.common import phones, errors, summary, dump
from e05.loop import PhoneLoop, prior
from ruasr.audio.io import load_audio
from ruasr.data.kaldi import load_data_dir
from ruasr.features.frontend import FeatureExtractor
from ruasr.storage.acoustic_io import load_acoustic
from e06.diagnose import ROOT, MODELS


def shared_graph(a, b):
    # Intersect observed triples, then remove orphaned overlaps to a fixed point.
    common = set(map(tuple, a)) & set(map(tuple, b))
    while True:
        starts = {(l,c) for l,c,r in common}
        ends = {(c,r) for l,c,r in common}
        keep = {(l,c,r) for l,c,r in common
                if (l == -1 or (l,c) in ends) and (r == -1 or (c,r) in starts)}
        if keep == common:
            return common
        common = keep


def describe(rows):
    stats = summary(rows)
    durations = [round(seg["duration"]*1000) for r in rows for seg in r["segments"] if seg["phone"] != "sil"]
    stats["duration_ms"] = dict(histogram=Counter(durations), mean=np.mean(durations),
                                p10_50_90=np.percentile(durations,[10,50,90]).tolist())
    vowels = set("aoueyi")
    hard = set("bpvfkgdztslmnrh")
    soft = {c+"j" for c in hard}
    for key, group in (("vowels",vowels), ("hard", hard), ("soft", soft)):
        counts = Counter()
        for pair, n in stats["confusion"].items():
            a,b = pair.split("→")
            if a in group and a != b:
                counts[pair] = n
        stats[key] = counts.most_common(5)
    return stats


def evaluate(name, shared=None):
    start = perf_counter()
    am, cfg, cmn, _ = load_acoustic(MODELS[name])
    scorer = am.scorer()
    if shared is not None:
        ids = [i for i,c in enumerate(am.contexts) if tuple(c) in shared]
        am.bank = copy(am.bank)
        am.contexts = am.contexts[ids]
        am.bank.pdf_ids = am.bank.pdf_ids[ids]
        am.bank.transition_ids = am.bank.transition_ids[ids]
    decoder = PhoneLoop(am, prior(am.phones), 0.)
    fe = FeatureExtractor(cfg, cmn)
    rows = []
    for u in load_data_dir("data/dev_small", need_text=True):
        e = scorer.log_likelihoods(fe.extract(load_audio(u.wav))).astype(float)
        result = decoder.decode(e)
        ref = phones(u.text)
        rows.append(dict(id=u.id, reference=ref, **errors(ref, result["hypothesis"]), **result))
    stats = describe(rows)
    label = name + ("_common" if shared is not None else "_uniform")
    dump(dict(records=rows, contexts=len(am.contexts), seconds=perf_counter()-start, **stats),
         ROOT/(label+".json"))
    print(label, len(am.contexts), stats["PER"], flush=True)


if __name__ == "__main__":
    a, b = [load_acoustic(MODELS[k])[0] for k in ("E02","Golos100")]
    if a.phones != b.phones:
        raise ValueError("incompatible phone inventories")
    common = shared_graph(a.contexts,b.contexts)
    for name in MODELS:
        evaluate(name)
    for name in ("E02","Golos100"):
        evaluate(name,common)
