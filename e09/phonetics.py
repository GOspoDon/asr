"""Within-model pronunciation probes on fixed words and identical frames."""
from collections import defaultdict
import hashlib
from statistics import median

from e05.common import dump, emissions
from e05.lexical import constrained
from ruasr.audio.io import load_audio
from ruasr.data.kaldi import load_data_dir
from ruasr.runtime.model import ASRModel
from .groups import dictionaries
from .profile import ROOT


def probes():
    base, variants = dictionaries()
    candidates = defaultdict(list)
    for u in load_data_dir("data/dev",need_text=True):
        words = u.text.split()
        if not all(w in base for w in words):
            continue
        for i,w in enumerate(words):
            for kind in variants.get(w,{}):
                key = hashlib.sha256(f"E09:42:{u.id}:{i}".encode()).digest()
                candidates[kind].append((key,u.id,i))
    by_id = defaultdict(list)
    for kind,items in candidates.items():
        for _,uid,i in sorted(items)[:100]:
            by_id[uid].append((kind,i))
    return by_id


def run(arm):
    # Load a private copy of v1, no word prior and no change to packaged files.
    m = ASRModel.load(f"models/E08_{arm}_tri",lexicon_path="experiments/E01_lexicon.txt")
    variants = dictionaries()[1]
    selected = probes()
    records = defaultdict(list)
    for u in load_data_dir("data/dev",need_text=True):
        if u.id not in selected:
            continue
        words = u.text.split()
        e = emissions(m,load_audio(u.wav))
        base = constrained(m,m.decoder_cfg,e,words)
        for kind,i in selected[u.id]:
            w = words[i]
            p = variants[w][kind]
            m.lexicon.prons[w].append(p)
            try:
                alt = constrained(m,m.decoder_cfg,e,words,
                                  fixed={j:int(i==j) for j in range(len(words))})
            finally:
                m.lexicon.prons[w].pop()
            if not (base["reachable"] and alt["reachable"]):
                raise ValueError(u.id)
            diff = alt["score"]-base["score"]
            records[kind].append(dict(uid=u.id,index=i,word=w,delta=diff))
    summary = {k:dict(n=len(rows),wins=sum(r["delta"]>1e-6 for r in rows),
                      ties=sum(abs(r["delta"])<=1e-6 for r in rows),
                      median=median(r["delta"] for r in rows)) for k,rows in records.items()}
    print(arm,summary,flush=True)
    dump(dict(summary=summary,records=records),ROOT/("phones_"+arm+".json"))


if __name__=="__main__":
    for arm in ("v1","v2"):
        run(arm)
