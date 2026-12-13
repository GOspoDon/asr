"""Build matched E08 labels using train only. No acoustic training."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
import numpy as np

from e05.common import dump, model
from e05.lexical import constrained
from e07.lexicon import convert, table, ROOT as SOURCE
from ruasr.data.kaldi import load_data_dir
from ruasr.phonetics.g2p import Lexicon, normalize_text, all_phones
from ruasr.phonetics.g2p_v2 import G2PV2, context, project, EXTRA, HOM, SPELL, SPECIAL
from ruasr.storage.feature_store import FeatureStore, source_key

ROOT = Path("experiments/E08")


def resources(base):
    mfa = {}
    with (SOURCE/"russian.dict").open(encoding="utf8") as f:
        for line in f:
            w,*scores,seq = line.strip().split("\t")
            w = w.replace("ё","е")
            if w not in base or "spn" in seq.split():
                continue
            prob = float(scores[0]) if scores else 0
            if prob > mfa.get(w,(-1,))[0]:
                mfa[w] = prob,tuple(x for p in seq.split() for x in convert(p))
    return G2PV2(table("stress",base),table("yo",base),{w:p for w,(_,p) in mfa.items()})


def estimate(rows,store,options,limit):
    """One coordinate per utterance. Hold all other words at baseline."""
    teacher = model("E01")
    if teacher.feat_cfg!=store.cfg or not np.array_equal(teacher.cmn_prior,store.prior):
        raise ValueError("teacher frontend mismatch")
    counts, evidence = {}, {}
    for u in sorted(rows,key=lambda u:hashlib.sha256(("42:"+u.id).encode()).digest()):
        if len(evidence)>=limit:
            break
        words = normalize_text(u.text)
        for i,w in enumerate(words):
            labels = [project(p) for p in options[w]]
            if (len(set(labels))!=len(labels) or len(labels)<2
                    or context(words,i) is not None or words.count(w)>1):
                continue
            e = teacher.scorer.log_likelihoods(store[u.id]).astype(float)
            old = teacher.lexicon.prons[w]
            scores = []
            try:
                for p in labels:
                    teacher.lexicon.prons[w] = [p]
                    r = constrained(teacher,teacher.decoder_cfg,e,words)
                    if r["reachable"]:
                        scores.append(r["score"])
            finally:
                teacher.lexicon.prons[w] = old
            if len(scores)==len(labels):
                counts.setdefault(w,Counter())[int(np.argmax(scores))] += 1
                evidence[u.id,i] = np.array(scores)-max(scores)
            break
    return counts,evidence


def build(options,rows,base,counts,evidence,extended):
    lex = Lexicon()
    if extended:
        lex.extra_phones = EXTRA
    mapping = {}
    for w,prons in options.items():
        # Two pseudocounts for the rule, one for each alternative.
        mass = np.array([counts.get(w,{}).get(i,0)+1+(i==0) for i in range(len(prons))],float)
        mass /= mass.sum()
        probs = Counter()
        for i,p in enumerate(prons):
            q = p if extended else project(p)
            lex.add(w,q)
            probs[q] += mass[i]
            mapping[w,i] = lex.prons[w].index(q)
        if len(probs)>1:
            lex.weights[w] = [float(probs[q]) for q in lex.prons[w]]
    name = "extended" if extended else "v2"
    lex.save(ROOT/(name+".txt"))
    dist,changes,chosen = Counter(),Counter(),Counter()
    cues = overrides = 0
    for u in rows:
        words = normalize_text(u.text)
        for i,w in enumerate(words):
            k = context(words,i)
            if k is not None:
                cues += 1
                v = mapping[w,k]
            else:
                logp = np.log(lex.weights.get(w,[1.]))
                if (u.id,i) in evidence:
                    logp += evidence[u.id,i]
                    overrides += 1
                v = int(np.argmax(logp))
            if v:
                lex.choices[u.id,i] = v
            p = lex.prons[w][v]
            dist.update(p)
            chosen[w,v] += 1
            if p!=base.prons[w][0]:
                changes[w]+=1
    if not set(dist)<=set(all_phones()+lex.extra_phones):
        raise ValueError(set(dist)-set(all_phones()+lex.extra_phones))
    lex.save(ROOT/(name+"_train.txt"))
    with (ROOT/(name+"_audit.tsv")).open("w",encoding="utf8") as f:
        for w in sorted(options):
            for i,p in enumerate(lex.prons[w]):
                print(w,i,chosen[w,i],lex.log_weight(w,i)," ".join(base.prons[w][0])," ".join(p),sep="\t",file=f)
    return dict(changed_types=len(changes),changed_tokens=sum(changes.values()),top=changes.most_common(12),
                phones=dist,variants=Counter(map(len,lex.prons.values())),ambiguous_tokens=sum(
                    n for (w,v),n in chosen.items() if w in lex.weights),secondary=len(lex.choices),
                context=cues,scored=overrides)


def verify(rows,store,base):
    """Verify the actual serialized inputs, including merged variant indices."""
    plain,rich = [Lexicon.load(ROOT/(name+"_train.txt")) for name in ("v2","extended")]
    for name,lex in (("v2",plain),("extended",rich)):
        packed = Lexicon.load(ROOT/(name+".txt"))
        if (lex.words()!=base.words() or packed.prons!=lex.prons or packed.weights!=lex.weights
                or packed.choices or packed.extra_phones!=lex.extra_phones):
            raise ValueError(f"{name}: incompatible training and decoding lexicons")
    margins = []
    for u in rows:
        words = normalize_text(u.text)
        p = [plain.prons[w][i] for w,i in plain.selected(u.id,words)]
        q = [project(rich.prons[w][i]) for w,i in rich.selected(u.id,words)]
        if p!=q:
            raise ValueError(f"{u.id}: different token choices")
        # Three mandatory states per phone, optional pauses.
        margins.append(store.refs[u.id].frames-3*sum(map(len,p)))
    if min(margins)<0:
        raise ValueError("unreachable training transcript")
    return min(margins)


def main(limit):
    ROOT.mkdir(exist_ok=True,parents=True)
    rows = load_data_dir("data/train",need_text=True)
    store = FeatureStore("features/train",source_key(rows))
    base = Lexicon.load("experiments/E01_lexicon.txt")
    g = resources(base)
    freq = Counter(w for u in rows for w in normalize_text(u.text))
    if set(freq)!=set(base.prons) or set(store.refs)!={u.id for u in rows}:
        raise ValueError("E01 inputs changed")
    options = {w:g.variants(w) for w in base.words()}
    counts,evidence = estimate(rows,store,options,limit)
    summary = dict(types=len(freq),tokens=sum(freq.values()),records=len(rows),
                   frames=sum(r.frames for r in store.refs.values()),stress=len(g.stress),
                   yo=len(g.yo),mfa=len(g.mfa),abbr=sum(freq[w] for w in SPELL|set(SPECIAL)),
                   hom=sum(freq[w] for w in HOM),votes=counts,
                   baseline=Counter(p for w,n in freq.items() for _ in range(n) for p in base.prons[w][0]))
    for extended,name in enumerate(("v2","extended")):
        summary[name] = build(options,rows,base,counts,evidence,extended)
        print(name,summary[name]["changed_tokens"],flush=True)
    summary["min_spare_frames"] = verify(rows,store,base)
    dump(summary,ROOT/"audit.json")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit",type=int,default=256)
    main(parser.parse_args().limit)
