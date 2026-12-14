"""Paired evaluation of the E08 models on Golos dev, no tuning."""
from collections import Counter, defaultdict
import json
import numpy as np
from e05.common import dump
from ruasr.data.kaldi import read_kv
from ruasr.phonetics.g2p_v2 import SPELL, SPECIAL
from ruasr.evaluation.metrics import edit_ops, wer, cer
from .profile import tags, ROOT
from .groups import SENTENCES, FAMILY, groups, dictionaries


def alignment(a,b):
    # Same tie breaks as edit_ops (diagonal, deletion, insertion).
    d = [[0]*(len(b)+1) for _ in range(len(a)+1)]
    for i in range(len(a)+1):
        for j in range(len(b)+1):
            d[i][j] = i+j if not i or not j else min(
                d[i-1][j-1]+(a[i-1]!=b[j-1]),d[i-1][j]+1,d[i][j-1]+1)
    i,j = len(a),len(b)
    result = []
    while i or j:
        if i and j and d[i][j]==d[i-1][j-1]+(a[i-1]!=b[j-1]):
            result.append((a[i-1],b[j-1]))
            i,j = i-1,j-1
        elif i and d[i][j]==d[i-1][j]+1:
            result.append((a[i-1],None))
            i -= 1
        else:
            result.append((None,b[j-1]))
            j -= 1
    return result[::-1]


def paired_ci(lengths,errors,repeats=2000):
    # Paired utterance bootstrap, independent of record lengths.
    rng = np.random.default_rng(42)
    lengths,errors = np.asarray(lengths),np.asarray(errors)
    estimates = []
    for _ in range(repeats//50):
        indices = rng.integers(len(lengths),size=(50,len(lengths)))
        estimates.extend(errors[indices].sum(axis=1)/lengths[indices].sum(axis=1))
    return np.percentile(estimates,[2.5,97.5]).tolist()


def slices(k,w,train):
    yield "all"
    if not any(t in SPELL or t in SPECIAL for t in w):
        yield "without_expansions"
    if k in SENTENCES:
        yield "sentences"
    yield "short" if len(w)<=3 else "long" if len(w)>=8 else "middle"
    if "long_filtered" in tags(w):
        yield "filtered"
    if all(t in dictionaries()[0] for t in w):
        yield "in_vocab"
    if " ".join(w) not in train:
        yield "new_text"


def load_run(run,refs):
    """Keep the original partial TSV intact. Never infer missing timing data."""
    split = run=="v2_v2" and not (ROOT/"v2_v2.json").exists()
    stem = "tail" if split else run
    reported = json.loads((ROOT/(stem+".json")).read_text(encoding="utf8"))
    lines = (ROOT/(stem+".tsv")).read_text(encoding="utf8").splitlines()
    data = [s.split("\t") for s in lines]
    if len(data)!=reported["utterances"]:
        raise ValueError(stem)
    a,b = [r for i,r,h in data],[h for i,r,h in data]
    if abs(wer(a,b)-reported["wer"])>1e-10 or abs(cer(a,b)-reported["cer"])>1e-10:
        raise ValueError(f"{stem}: unexpected metrics")
    if split:
        prefix = (ROOT/"v2_v2.tsv").read_text(encoding="utf8").splitlines()
        data = [s.split("\t") for s in prefix]+data
    if len(data)!=len(refs) or {i:r for i,r,h in data}!=refs:
        raise ValueError(run)
    return reported["decoder"],{i:h for i,r,h in data}


def analyze():
    train = set(read_kv("data/train/text").values())
    refs = read_kv("data/dev/text")
    if not SENTENCES<=refs.keys():
        raise ValueError("unexpected dev split")
    runs = ("v1_v1","v1_v2","v2_v1","v2_v2","v2_unweighted")
    selections = defaultdict(list)
    for k,r in refs.items():
        for label in slices(k,r.split(),train):
            selections[label].append(k)
    output,errors = {},{}
    settings = None
    for run in runs:
        decoder,hyp = load_run(run,refs)
        if settings is None:
            settings = decoder
        if settings!=decoder:
            raise ValueError(f"{run}: decoder mismatch")
        stats,counts,examples = {},defaultdict(Counter),Counter()
        ops = {}
        for k,r in refs.items():
            a,b = r.split(),hyp[k].split()
            ops[k] = edit_ops(a,b)
            for w,h in alignment(a,b):
                if w is None:
                    continue
                for group in groups(w):
                    c = counts[group]
                    c["n"] += 1
                    c["correct"] += int(w==h)
                    c["deleted"] += int(h is None)
                    c["oov"] += int(w not in dictionaries()[0])
                    if group=="forms" and w!=h and FAMILY[w]==FAMILY.get(h):
                        c["same_family"] += 1
                        examples[w+"→"+h] += 1
        for label,ids in selections.items():
            a,b = [refs[k] for k in ids],[hyp[k] for k in ids]
            tokens = " ".join(a).split()
            stats[label] = dict(n=len(a),words=len(tokens),wer=wer(a,b),cer=cer(a,b),
                                oov=sum(w not in dictionaries()[0] for w in tokens),
                                sdi=np.sum([ops[k] for k in ids],axis=0).tolist())
        output[run] = dict(stats=stats,counts=counts,examples=examples.most_common(12))
        errors[run] = {k:sum(v) for k,v in ops.items()}
    for label,ids in selections.items():
        diff = [errors["v2_v2"][k]-errors["v1_v1"][k] for k in ids]
        output["v2_v2"]["stats"][label]["delta_ci"] = paired_ci(
            [len(refs[k].split()) for k in ids],diff)
    dump(output,ROOT/"report.json")


if __name__=="__main__":
    analyze()
