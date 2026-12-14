"""Read-only E09 diagnostics. Outputs stay under experiments/E10."""
from collections import Counter
from pathlib import Path
import json
from time import perf_counter

import numpy as np
from e05.common import dump, errors, summary
from e05.loop import PhoneLoop, prior
from e06.phones import shared_graph
from ruasr.audio.io import load_audio
from ruasr.data.kaldi import load_data_dir
from ruasr.evaluation.conditional import reference, compare
from ruasr.features.frontend import FeatureExtractor
from ruasr.phonetics.g2p import Lexicon
from ruasr.storage.acoustic_io import load_acoustic
from ruasr.storage.alignment import read_alignment, reference as location
from ruasr.storage.triphone import load_tied

ROOT = Path("experiments/E10")
ARMS = ("v1","v2")


def durations(arm,model):
    root = Path(f"experiments/E08/E08_{arm}_tri")
    folder = root/"alignments"
    groups = {key: Counter() for key in ("sil","0","1","2")}
    counts = np.zeros(len(model.weights),dtype=np.int64)
    with (folder/"index.tsv").open(encoding="utf8") as f:
        next(f)
        for line in f:
            uid,file,n = line.split()
            a = read_alignment(location(folder,file,int(n)))
            start = np.r_[0,np.flatnonzero((a[1:]!=a[:-1]).any(axis=1))+1]
            lengths = np.diff(np.r_[start,len(a)])
            states = a[start]
            if not np.array_equal(states[:,2],model.bank.pdf_ids[states[:,0],states[:,1]]):
                raise ValueError(uid)
            sil = model.contexts[states[:,0],1]==model.sil_id
            groups["sil"].update(lengths[sil].tolist())
            for j in range(3):
                groups[str(j)].update(lengths[(~sil)&(states[:,1]==j)].tolist())
            counts += np.bincount(a[:,2],minlength=len(counts))
    bw = np.array(json.loads((root/"metrics.json").read_text(encoding="utf8"))["occupancy"])
    if not np.isclose(counts.sum(),bw.sum()):
        raise ValueError("occupancy mismatch")
    stats = {}
    for key,c in groups.items():
        x = np.repeat(list(c),list(c.values()))
        stats[key] = dict(n=len(x),one=c[1]/len(x),mean=x.mean(),p=np.percentile(x,[10,50,90,99]).tolist())
    for key,x in (("viterbi",counts),("bw",bw)):
        stats[key] = dict(p=np.percentile(x,[0,10,50,90,100]).tolist(),low=int((x<500).sum()),
                          zero=int((x==0).sum()),frames=float(x.sum()))
    return stats


def main():
    ROOT.mkdir(exist_ok=True,parents=True)
    models = {k:load_tied(f"models/E08_{k}_tri") for k in ARMS}
    lex = {k:Lexicon.load(f"models/E08_{k}_tri/lexicon.txt") for k in ARMS}
    a,b = [models[k][0] for k in ARMS]
    if a.phones!=b.phones:
        raise ValueError("phones")
    common = sorted(shared_graph(a.contexts,b.contexts))
    dev = load_data_dir("data/dev",need_text=True)
    small = load_data_dir("data/dev_small",need_text=True)
    for k in ARMS:
        am,tree,cfg,cmn = models[k]
        mono = load_acoustic(f"models/E08_{k}_mono")[0]
        result = dict(duration=durations(k,am),contexts=len(common))
        for ref in ARMS:
            result["conditional_"+ref] = compare(dev,mono,am,tree,cfg,cmn,.3,6,
                                                  lexicon=lex[ref],contextual=ref=="v2")
        print(k,result,flush=True)
        dump(result,ROOT/(k+".json"))
        ids = {tuple(c):i for i,c in enumerate(am.contexts)}
        idx = [ids[c] for c in common]
        am.contexts = am.contexts[idx]
        am.bank.pdf_ids = am.bank.pdf_ids[idx]
        am.bank.transition_ids = am.bank.transition_ids[idx]
        decoder = PhoneLoop(am,prior(am.phones),0.)
        fe = FeatureExtractor(cfg,cmn)
        scorer = am.scorer()
        rows = {r:[] for r in ARMS}
        t = perf_counter()
        for u in small:
            e = scorer.log_likelihoods(fe.extract(load_audio(u.wav))).astype(float)
            hyp = decoder.decode(e)["hypothesis"]
            for r in ARMS:
                seq = reference(u.text.split(),lex[r],r=="v2")
                phones = [p for word in seq for p in word]
                rows[r].append(errors(phones,hyp))
        result["loop_s"] = perf_counter()-t
        for r in ARMS:
            result["per_"+r] = summary(rows[r])
        dump(result,ROOT/(k+".json"))


if __name__=="__main__":
    main()
