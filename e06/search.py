"""Paired CPU decoder experiments on deterministic disjoint subsets of dev."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import hashlib
from pathlib import Path
from time import perf_counter

from e05.common import emissions, model, dump
from ruasr.audio.io import load_audio
from ruasr.data.kaldi import load_data_dir
from ruasr.decoding.token_passing import StreamingDecoder
from ruasr.evaluation.metrics import cer, wer, edit_ops

ROOT = Path("experiments/E06")
BASE = (768, 10, 0)
AXES = [BASE, (1536,10,0), (3072,10,0)] + [(768,l,0) for l in (3,5,7,15)] + [
    (768,10,p) for p in (-5,-10,-20,-30)]


def split():
    dev = load_data_dir("data/dev", need_text=True)
    small = {u.id for u in load_data_dir("data/dev_small")}
    def rank(u):
        return hashlib.sha256(("E06-42-"+u.id).encode()).digest()
    ordered = sorted(dev, key=rank)
    return ([u for u in ordered if u.id in small][:16],
            [u for u in ordered if u.id not in small][:24])


def init():
    global m
    m = model("Golos100")
    _ = m.tree, m.scorer


def decode(job):
    u, modes = job
    x = load_audio(u.wav)
    t = perf_counter()
    e = emissions(m, x)
    prep = perf_counter()-t
    rows = []
    for key, (active, scale, penalty, ahead, merge) in modes.items():
        cfg = replace(m.decoder_cfg, max_active=active, lm_scale=scale, word_penalty=penalty)
        d = StreamingDecoder(m.tree, m.lm, cfg, lookahead=ahead, recombine_first=merge)
        t = perf_counter()
        d.advance(e)
        h = d.finalize()
        seconds = prep + perf_counter()-t
        rows.append((key, dict(id=u.id, ref=u.text, hyp=h.text, seconds=seconds,
                               audio=len(x)/16000, failed=int(not h.words),
                               oov=sum(w not in m.lexicon for w in u.text.split()))))
    return rows


def metrics(rows):
    a, b = [r["ref"] for r in rows], [r["hyp"] for r in rows]
    s,d,i = map(sum, zip(*(edit_ops(x.split(), y.split()) for x,y in zip(a,b))))
    return dict(n=len(a), wer=wer(a,b), cer=cer(a,b), S=s, D=d, I=i,
                oov=sum(r["oov"] for r in rows)/sum(len(x.split()) for x in a),
                failed=sum(r["failed"] for r in rows),
                rtf=sum(r["seconds"] for r in rows)/sum(r["audio"] for r in rows))


def run(stage, jobs, configs):
    tune, valid = split()
    rows = valid if stage in ("valid", "ablation") else tune
    modes = {f"{a}_{l}_{p}": (a,l,p,False,False) for a,l,p in configs}
    if stage == "full":
        rows = load_data_dir("data/dev", need_text=True)
        modes = {f"both_{a}_{l}_{p}": (a,l,p,True,True) for a,l,p in configs}
    if stage in ("budget", "confirm", "mic"):
        if stage == "confirm":
            excluded = {u.id for u in valid + load_data_dir("data/dev_small")}
            rows = sorted((u for u in load_data_dir("data/dev") if u.id not in excluded),
                          key=lambda u: hashlib.sha256(("E06-42-"+u.id).encode()).digest())[:64]
        if stage == "mic":
            rows = load_data_dir("data/dev_mic", need_text=True)
        modes = {"baseline": (*BASE,False,False)}
        modes.update({f"both_{a}_{l}_{p}": (a,l,p,True,True) for a,l,p in configs})
    if stage == "ablation":
        modes = {name: (*configs[0], ahead, merge) for name,ahead,merge in (
            ("baseline",False,False), ("merge",False,True), ("ahead",True,False), ("both",True,True))}
    results = {k: [] for k in modes}
    t = perf_counter()
    with ProcessPoolExecutor(jobs, initializer=init) as pool:
        for group in pool.map(decode, [(u,modes) for u in rows]):
            for k, row in group:
                results[k].append(row)
            print(group[0][1]["id"], flush=True)
    stats = {k:metrics(v) for k,v in results.items()}
    dump(dict(wall=perf_counter()-t, jobs=jobs, modes=modes, stats=stats, rows=results), ROOT/(stage+".json"))
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("axes","combos","valid","ablation","budget","confirm","mic","full"))
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("settings", nargs="*", help="active,scale,penalty")
    args = parser.parse_args()
    settings = [tuple(map(int, x.split(","))) for x in args.settings]
    if args.stage == "axes":
        settings = AXES
    elif args.stage == "valid":
        settings = [BASE, *settings]
    run(args.stage, args.jobs, settings or [BASE])
