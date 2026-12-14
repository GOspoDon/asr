"""Report aggregates only. Private hypotheses and IDs stay in experiments/."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np
from e05.common import errors
from e09.groups import COMMON, FAMILY
from ruasr.data.kaldi import load_data_dir
from ruasr.evaluation.metrics import cer
from ruasr.language.arpa import ArpaLM, BOS, EOS
from ruasr.phonetics.g2p import normalize_text
from .mix import Mixture
from .run import BASE, ROOT, SETS, check_run
from .train import vocabulary

SIZES = (44537, 50000, 100000)


def references():
    return {ds:{u.id:" ".join(normalize_text(u.text))
                for u in load_data_dir("data/"+ds, need_text=True)}
            for ds in SETS if (Path("data")/ds/"text").exists()}


def ppl(lm, refs, vocab):
    # Score identical positions across all arms. Skip OOV targets, not history.
    total = n = 0
    for ref in refs:
        h = (BOS,BOS)
        for w in [*ref.split(), EOS]:
            if w == EOS or w in vocab:
                total += lm.logprob(w,h)
                n += 1
            h = h[1], w
    return math.exp(-total/n), n


def score_text(size, refs, base, original):
    lex = vocabulary(size)
    general = ArpaLM.load(str(ROOT/f"{size}.arpa"))
    vocab = set(lex.words())
    if not (len(vocab) == size and original <= vocab and set(general.vocab()) == vocab):
        raise ValueError("unmatched LM / pronunciation vocabulary")
    phones = set((BASE/"phones.txt").read_text(encoding="utf8").split())
    missing = {p for ps in lex.prons.values() for pronunciation in ps for p in pronunciation} - phones
    if missing:
        raise ValueError(missing)
    arms = {"base": base, "text": general, "mix": Mixture(base, general)}
    report = {}
    for arm, lm in arms.items():
        name = f"{arm}-{size}"
        report[name] = {}
        for ds, data in refs.items():
            value, n = ppl(lm, data.values(), original)
            local, m = ppl(lm, data.values(), original if arm == "base" else vocab)
            report[name][ds] = dict(ppl=value, count=n, local=local, local_count=m,
                                    oov=sum(w not in vocab for t in data.values() for w in t.split()))
    return report


def perplexities():
    refs = references()
    golos = ArpaLM.load(str(BASE/"lm.arpa.gz"))
    original = set(golos.vocab())
    scores = {}
    previous = {}
    for size in SIZES:
        current = vocabulary(size).prons
        if any(current.get(w) != p for w,p in previous.items()):
            raise ValueError("pronunciation change in nested lexicons")
        previous = current
        scores.update(score_text(size, refs, golos, original))
        print(size, "verified", flush=True)
    (ROOT/"ppl.json").write_text(json.dumps(scores,indent=2),encoding="utf8")


def group(rows, words):
    ref = sum(v for (r,h),v in rows.items() if r in words)
    correct = sum(v for (r,h),v in rows.items() if r in words and r == h)
    return [correct,ref]


def measure(rows, additions=()):
    counts = Counter()
    pairs = Counter()
    for r in rows:
        err = errors(r["ref"].split(), r["hyp"].split())
        for key in ("S","I","D","N"):
            counts[key] += err[key]
        for pair,n in err["confusion"].items():
            pairs[tuple(pair.split("→"))] += n
    percent = sum(counts[k] for k in "SID")*100/counts["N"]
    return dict(**counts, wer=percent, cer=100*cer([r["ref"] for r in rows],[r["hyp"] for r in rows]),
                common=group(pairs,COMMON), forms=group(pairs,FAMILY), added=group(pairs,additions),
                rtf=sum(r["proc"] for r in rows)/sum(r["audio"] for r in rows),
                final_ms=float(np.percentile([r["final"]*1000 for r in rows],95)),
                block_ms=float(np.percentile([r["block"]*1000 for r in rows],95)),
                audio=sum(r["audio"] for r in rows), failed=sum(r["failed"] for r in rows))


def report():
    refs = references()
    scores = json.loads((ROOT/"ppl.json").read_text(encoding="utf8"))
    results = {}
    original = set(vocabulary(44537).words())
    expansion = {str(size):set(vocabulary(size).words())-original for size in SIZES}
    for name in sorted(scores):
        path = ROOT/(name+".jsonl")
        arm, size = name.split("-")
        check_run(arm, int(size), path)
        rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
        sets = {}
        for ds, data in refs.items():
            sample = [r for r in rows if r["set"] == ds]
            if len(sample) != len(data) or {r["id"]:r["ref"] for r in sample} != data:
                raise ValueError(f"{name} {ds} incomplete")
            sets[ds] = dict(**measure(sample, expansion[size]), **scores[name][ds])
        general = [r for r in rows if r["set"] == "dev_general"]
        groups = {k:measure([r for r in general if r["id"].split("-")[-2] == k])
                  for k in sorted({r["id"].split("-")[-2] for r in general})}
        read = [r for r in general if r["id"].split("-")[-2] != "free"]
        if read:
            groups["read"] = measure(read)
        results[name] = dict(meta=rows[0]["meta"], rss=max(r["peak"] for r in rows),
                             scores=sets, categories=groups)
    (ROOT/"report.json").write_text(json.dumps(results,indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ppl", action="store_true")
    args = parser.parse_args()
    perplexities() if args.ppl else report()
