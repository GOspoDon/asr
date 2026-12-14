"""Private E13 replay. No audio or model writes."""
import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
from e05.lexical import constrained
from ruasr.audio.endpoint import Segmenter
from ruasr.audio.io import load_audio
from ruasr.data.kaldi import load_data_dir
from ruasr.evaluation.metrics import edit_ops
from ruasr.language.arpa import ArpaLM
from ruasr.runtime.model import ASRModel, recognize_waveform
from ruasr.storage.triphone import load_tied
from ruasr.features.frontend import FeatureExtractor
from ruasr.training.alignment import compile_graph, viterbi

SR = 16000
BASE = Path("models/E04_Golos100_tri")
ROOT = Path("experiments/E13")
GRID = [(p,.3) for p in (0,-10,-20,-30,-40)] + [(0,s) for s in (.1,.5,.7)]


def blank(seconds):
    return np.zeros(round(SR*seconds),dtype="f4")


def synthetic():
    for s in (1,3,5,10,30):
        yield f"zero-{s}",blank(s), "", [(0,s)]
    for level in (-65,-50):
        noise = np.random.default_rng(42).standard_normal(SR*5).astype("f4")
        yield f"noise{level}",noise*10**(level/20), "", [(0,5)]


def cases():
    yield from synthetic()
    data = load_data_dir("data/dev_general",need_text=True)
    words = [u for u in data if "-word-" in u.id]
    phrases = [u for u in data if "-sentence-" in u.id]
    if len(words)<3 or len(phrases)<2:
        raise ValueError("need three words and two sentences in dev_general")
    for i,u in enumerate(words[:3]):
        x = load_audio(u.wav)
        for t in ((1,) if i==2 else (0,1,3)):
            start = t+len(x)/SR
            yield f"word{i}-{t}",np.concatenate([blank(t),x,blank(t)]),u.text,(
                [(0,t),(start,start+t)] if t else [])
    a,b = phrases[:2]
    x,y = load_audio(a.wav),load_audio(b.wav)
    for t in (0,.4,1,3):
        yield f"join-{t}",np.concatenate([x,blank(t),y]),a.text+" "+b.text,(
            [(len(x)/SR,len(x)/SR+t)] if t else [])


def segments(x):
    # Same Segmenter and complete 20 ms frames as live, on a 16 kHz stream.
    vad = Segmenter(SR,end_silence_s=.8,max_utt_s=30.)
    start = None
    stop = 0
    for i in range(0,len(x),vad.fl):
        for kind,audio in vad.push(x[i:i+vad.fl]):
            if kind=="start":
                start = i+vad.fl-len(audio)
            if kind=="end":
                yield start,stop
                start = None
            else:
                stop = i+vad.fl
    if vad.flush():
        yield start,stop


def acoustic(am, e):
    sil = am.sil_hmm_id
    ids = am.bank.pdf_ids[sil]
    speech = np.unique(am.bank.pdf_ids[am.contexts[:,1]!=am.sil_id])
    a,b = e[:,ids].max(1),e[:,speech].max(1)
    g = compile_graph([[sil]],sil,am.bank,0.)
    path,score = viterbi(g,e[:,g.pid])
    return dict(sil_max=float(a.mean()),speech_max=float(b.mean()),sil_wins=float((a>b).mean()),
                only_sil=float(score) if path is not None else None,
                only_sil_frames=np.bincount(path,minlength=3).tolist() if path is not None else [])


def probe(model):
    am,_,cfg,prior = load_tied(str(model))
    fe = FeatureExtractor(cfg,prior)
    scorer = am.scorer()
    for name,x,_,_ in synthetic():
        stats = ""
        if name=="zero-1" or "noise" in name:
            stats = acoustic(am,scorer.log_likelihoods(fe.extract(x[:SR])).astype(float))
        print(name,len(list(segments(x))),stats)


class Tap:
    def __init__(self, base):
        self.base = base
        self.blocks = []

    def log_likelihoods(self, x):
        e = self.base.log_likelihoods(x)
        self.blocks.append(e)
        return e


def analyze(rec,x,offset,gaps,ref):
    m = rec.model
    cfg = rec.decoder.cfg
    m.scorer.blocks.clear()
    r = recognize_waveform(rec,x,chunk_ms=20)
    e = np.concatenate(m.scorer.blocks).astype(float)
    out = dict(offset=offset,seconds=len(x)/SR,hyp=r.text,acoustic=acoustic(m.acoustic,e),
               score=float(r.score) if math.isfinite(r.score) else None,
               decoder_ends=[offset+end for _,end in r.words],gap_scores=[])
    for left,right in gaps:
        # Restrict to frames away from the joins and their derivative context.
        start = max(0, math.ceil((left+.1-offset)*100))
        stop = min(len(e), math.floor((right-.1-offset)*100))
        if stop-start>=3:
            out["gap_scores"].append(dict(begin=offset+start/100,end=offset+stop/100,
                                          **acoustic(m.acoustic,e[start:stop])))
    for key,words in [("hyp_path",r.text.split()),("ref_path",ref.split())]:
        if not words:
            continue
        d = constrained(m,cfg,e,words)
        if not d["reachable"]:
            out[key] = d
            continue
        sil = []
        for s in d["segments"]:
            if s["word_index"]<0:
                states = d["states"][round(s["begin"]*100):round(s["end"]*100)]
                sil.append(np.bincount(states,minlength=3).tolist())
        labels = []
        for w in d["words"]:
            a,b = offset+w["begin"],offset+w["end"]
            labels.append(dict(word=w["word"],begin=a,end=b,
                               inside=any(l<=a and b<=h for l,h in gaps)))
        out[key] = dict(words=labels,sil_frames=sil,parts=d["components"],score=d["score"],
                        advantage=d["score"]-r.score if math.isfinite(r.score) else None)
    return out


def evaluate(model,lm,quick):
    general = lm=="text"
    m = ASRModel.load(str(model),lexicon_path="experiments/E11/100000.txt" if general else str(BASE/"lexicon.txt"))
    m.lm = ArpaLM.load("experiments/E11/100000.arpa" if general else str(BASE/"lm.arpa.gz"))
    m.set_scorer(Tap(m.scorer))
    cfg = m.decoder_cfg.preset("e06")
    ROOT.mkdir(exist_ok=True,parents=True)
    path = ROOT/f"{model.name}-{lm}{'-quick' if quick else ''}.jsonl"
    with path.with_suffix(".tmp").open("w", encoding="utf8") as f:
        for name,x,ref,gaps in cases():
            if quick and name not in ("zero-1","zero-3"):
                break
            for penalty,p in GRID if name in ("word2-1","zero-3") and not quick else GRID[:1]:
                rec = m.recognizer(replace(cfg,word_penalty=penalty,sil_prob=p))
                for mode,intervals in [("file",[(0,len(x))]),("live",list(segments(x)))]:
                    rows = [analyze(rec,x[i:j],i/SR,gaps,ref if mode=="file" else "") for i,j in intervals]
                    hyp = " ".join(r["hyp"] for r in rows).split()
                    s,d,ins = edit_ops(ref.split(),hyp)
                    row = dict(name=name,mode=mode,penalty=penalty,sil_prob=p,ref=ref,gaps=gaps,
                               S=s,D=d,I=ins,segments=rows)
                    print(json.dumps(row,ensure_ascii=False,allow_nan=False),file=f,flush=True)
                    print(lm,name,mode,penalty,p,s,d,ins,flush=True)
    path.with_suffix(".tmp").replace(path)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",type=Path,default=BASE)
    parser.add_argument("--lm",choices=["both","golos","text"],default="both")
    parser.add_argument("--probe",action="store_true")
    parser.add_argument("--quick",action="store_true")
    a = parser.parse_args()
    if a.probe:
        probe(a.model)
    elif a.lm=="both":
        for lm in ("golos","text"):
            subprocess.run([sys.executable,"-m","e13.run","--model",str(a.model),"--lm",lm]
                           + (["--quick"] if a.quick else []),check=True)
    else:
        evaluate(a.model,a.lm,a.quick)
