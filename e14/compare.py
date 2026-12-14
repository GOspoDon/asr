"""Paired E13 replay; keep personal details under ignored experiments/ only."""
from dataclasses import replace
import json
import math
from pathlib import Path
import subprocess
import sys

from e13.run import BASE, GRID, SR, Tap, analyze, cases, segments
from ruasr.audio.io import load_audio
from ruasr.data.kaldi import load_data_dir
from ruasr.evaluation.metrics import cer, edit_ops
from ruasr.language.arpa import ArpaLM
from ruasr.phonetics.g2p import normalize_text
from ruasr.runtime.model import ASRModel, recognize_waveform
from .decoder import recognizer

ROOT = Path("experiments/E14")
MODELS = {"golos":BASE, "vox":Path("models/E12_tri")}


class Timed:
    def __init__(self,rec):
        self.rec = rec

    def __getattr__(self,key):
        return getattr(self.rec,key)

    def finalize(self):
        r = self.rec.finalize()
        self.seconds = r.proc_sec
        return r


def replay(m, cfg, x, intervals, ref, gaps, full):
    out = {}
    for branch in ("old","new"):
        rec = Timed(m.recognizer(cfg) if branch=="old" else recognizer(m,cfg))
        parts = []
        seconds = 0.
        for i,j in intervals:
            if full:
                data = analyze(rec,x[i:j],i/SR,gaps,ref)
            else:
                m.scorer.blocks.clear()
                r = recognize_waveform(rec,x[i:j],20)
                data = dict(hyp=r.text,score=r.score if math.isfinite(r.score) else None)
            if branch=="new":
                score = rec.decoder.empty_score()
                data["empty_score"] = score if math.isfinite(score) else None
            seconds += rec.seconds
            parts.append(data)
        out[branch] = dict(parts=parts,seconds=seconds)
    for a,b in zip(out["old"]["parts"],out["new"]["parts"]):
        expected = max(a["score"] if a["score"] is not None else -math.inf,
                       b["empty_score"] if b["empty_score"] is not None else -math.inf)
        if expected != (b["score"] if b["score"] is not None else -math.inf):
            raise ArithmeticError("lexical score changed")
        if b["hyp"] and b["hyp"]!=a["hyp"]:
            raise ArithmeticError("lexical path changed")
    return out


def evaluate(arm,lm):
    general = lm=="text"
    m = ASRModel.load(str(MODELS[arm]),lexicon_path="experiments/E11/100000.txt"
                      if general else str(BASE/"lexicon.txt"))
    m.lm = ArpaLM.load("experiments/E11/100000.arpa" if general else str(BASE/"lm.arpa.gz"))
    m.set_scorer(Tap(m.scorer))
    cfg = m.decoder_cfg.preset("e06")
    folder = ROOT/(arm+"-"+lm)
    folder.mkdir(exist_ok=True,parents=True)

    def one(name,x,ref,gaps,full):
        for penalty,p in GRID if name in ("word2-1","zero-3") else GRID[:1]:
            for mode in ("file","live"):
                dest = folder/f"{name}-{penalty}-{p}-{mode}.json"
                if dest.exists():
                    continue
                spans = [(0,len(x))] if mode=="file" else list(segments(x))
                result = replay(m,replace(cfg,sil_prob=p,word_penalty=penalty),x,spans,
                                ref if mode=="file" else "",gaps,full)
                row = dict(name=name,mode=mode,ref=ref,gaps=gaps,seconds=len(x)/SR,
                           penalty=penalty,p=p,**result)
                tmp = dest.with_suffix(".tmp")
                tmp.write_text(json.dumps(row,ensure_ascii=False,allow_nan=False),encoding="utf8")
                tmp.replace(dest)

    for case in cases():
        one(*case,True)
    for i,u in enumerate(load_data_dir("data/dev_small",need_text=True)):
        one(f"dev-{i}",load_audio(u.wav)," ".join(normalize_text(u.text)),[],False)


def metrics(rows,branch):
    refs = [r["ref"] for r in rows]
    hyps = [" ".join(p["hyp"] for p in r[branch]["parts"]).strip() for r in rows]
    n = sum(len(r.split()) for r in refs)
    s,d,i = map(sum,zip(*(edit_ops(r.split(),h.split()) for r,h in zip(refs,hyps))))
    parts = [p for r in rows for p in r[branch]["parts"]]
    return dict(S=s,D=d,I=i,N=n,WER=100*(s+d+i)/n if n else None,
                CER=100*cer(refs,hyps) if n else None,
                RTF=sum(r[branch]["seconds"] for r in rows)/sum(r["seconds"] for r in rows),
                failed=sum(p["score"] is None for p in parts),
                valid_empty=sum(not p["hyp"] and p["score"] is not None for p in parts),
                no_segment=sum(not r[branch]["parts"] for r in rows),
                in_gap=sum(w["inside"] for p in parts for w in p.get("hyp_path",{}).get("words",[])))


def summarize(folder):
    data = [json.loads(p.read_text(encoding="utf8")) for p in sorted(folder.glob("*.json"))]
    groups = {}
    for row in data:
        name = row["name"].split("-")[0]
        if name.startswith("noise"):
            name = "noise"
        elif name.startswith("word"):
            name = "word"
        if row["penalty"] or row["p"]!=.3:
            name = f'{name}-{row["penalty"]}-{row["p"]}'
        groups.setdefault(name+"-"+row["mode"],[]).append(row)
    return {k:{b:metrics(rows,b) for b in ("old","new")} for k,rows in groups.items()}


if __name__=="__main__":
    if len(sys.argv)==3:
        evaluate(*sys.argv[1:])
    else:
        if "report" not in json.loads(Path("experiments/E12/completed.json").read_text(encoding="utf8")):
            raise SystemExit("Wait for E12 report")
        result = {}
        for arm in MODELS:
            for lm in ("golos","text"):
                name = arm+"-"+lm
                print(name,flush=True)
                subprocess.run([sys.executable,"-m","e14.compare",arm,lm],check=True)
                result[name] = summarize(ROOT/name)
                (ROOT/"summary.json").write_text(json.dumps(result,indent=2),encoding="utf8")
