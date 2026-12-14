"""Paired fixed-text Viterbi. Change one word type at a time."""
from collections import defaultdict
from dataclasses import replace
import json
from e05.common import model, dump, emissions
from e05.lexical import constrained
from e06.diagnose import baseline
from ruasr.audio.io import load_audio
from ruasr.data.kaldi import load_data_dir
from ruasr.runtime.model import recognize_waveform
from .compare import sets, GROUPS
from .lexicon import ROOT, Lexicon, HOM, reduce_vowels


def pairs():
    m = model("Golos100")
    cfg = m.decoder_cfg.preset("e06")
    options = defaultdict(list)
    for k in GROUPS:
        for w, variants in Lexicon.load(ROOT/(k+".txt")).prons.items():
            for p in variants[1:]:
                options[w].append((k,p))
    for w in HOM:
        p = m.lexicon.prons[w][0]
        for j in range(len(w)):
            q = reduce_vowels(w,p,j)
            if q != p and ("hom",q) not in options[w]:
                options[w].append(("hom",q))
    seen = set()
    results = []
    skipped = []
    for key, data in [*sets().items(),("target",load_data_dir("data/dev",need_text=True))]:
        for u in data:
            if u.id in seen:
                continue
            seen.add(u.id)
            words = u.text.split()
            trials = [(w,k,p) for w in sorted(set(words)) for k,p in options[w]
                      if key!="target" or k in ("hom","abbr","yo","soft")]
            if not trials:
                continue
            if any(w not in m.lexicon for w in words):
                skipped.append(u.id)
                continue
            e = emissions(m,load_audio(u.wav))
            ref = constrained(m,cfg,e,words)
            for w,k,p in trials:
                original = m.lexicon.prons[w]
                try:
                    m.lexicon.prons[w] = [p]
                    alt = constrained(m,cfg,e,words)
                finally:
                    m.lexicon.prons[w] = original
                row = dict(id=u.id,split=key,word=w,group=k,phones=p)
                if ref["reachable"] and alt["reachable"]:
                    row["delta"] = alt["score"]-ref["score"]
                    row["acoustic"] = alt["components"]["acoustic"]-ref["components"]["acoustic"]
                results.append(row)
        dump(dict(skipped=skipped,rows=results),ROOT/"forced.json")
        print(key,len(results),flush=True)


def regressions():
    m = model("Golos100")
    cfg = m.decoder_cfg.preset("e06")
    old = {i:r for i,r,h in baseline("Golos100","dev")[1] if r==h}
    full = json.loads((ROOT.parent/"E06/full.json").read_text(encoding="utf8"))
    rows = []
    for u in load_data_dir("data/dev",need_text=True):
        if u.id not in old:
            continue
        hyp = next(r["hyp"] for r in full["rows"]["both_192_10_0"] if r["id"]==u.id)
        if hyp==u.text:
            continue
        x = load_audio(u.wav)
        e = emissions(m,x)
        delta = constrained(m,cfg,e,u.text.split())["score"]-constrained(m,cfg,e,hyp.split())["score"]
        outputs = [recognize_waveform(m.recognizer(replace(cfg,max_active=a)),x).text for a in (192,384,768)]
        assert outputs[0]==hyp
        rows.append(dict(id=u.id,ref=u.text,delta=delta,outputs=outputs))
    dump(rows,ROOT/"regressions.json")


if __name__ == "__main__":
    regressions()
    pairs()
