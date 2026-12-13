"""Run each mode in a fresh process. Times exclude interpreter startup."""
import ctypes
import os
import random
import sys
from pathlib import Path
from time import perf_counter as clock, sleep

from e05.common import model, dump
from ruasr.audio.io import load_audio
from ruasr.data.kaldi import load_data_dir
from ruasr.runtime.model import recognize_waveform
from ruasr.storage.experiment import peak_rss
from ruasr.language.arpa import BOS

ROOT = Path("experiments/E07")


def rss():
    if os.name == "nt":
        counters = (ctypes.c_size_t * 10)()
        if ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1), ctypes.byref(counters), ctypes.sizeof(counters)):
            return counters[2]
    return peak_rss()


def check(tree, preview):
    # Independent traversal from actual trie nodes, including terminal prefixes.
    def words(j):
        yield from tree.ends.get(j, ())
        for child, _, _ in tree.arcs[j]:
            if child != j:
                yield from words(child)
    rng = random.Random(42)
    nodes = [0] + [j for j, _, _ in tree.arcs[0]] + rng.sample(range(tree.sil_end+1,len(tree.arcs)), 500)
    histories = [(BOS,BOS), (BOS,"включи"), ("включи","мне"), ("неизвестно","в"), ("что","такое")]
    errors = []
    for j in nodes:
        labels = list(words(j))
        for h in histories:
            exact = max(preview.scale*preview.lm.logprob(w,h) for w in labels)
            errors.append(abs(exact-preview.best(preview.group[j], h)))
    return len(errors), max(errors)


def run(mode, seconds):
    data = load_data_dir("data/dev")
    t = clock()
    m = model("Golos100")
    loaded = clock()-t
    rec = m.recognizer(mode=mode)
    out = dict(load=loaded, ready=clock()-t, rss=rss())
    print(out, flush=True)
    latency = []
    for u in load_data_dir("data/dev_small")[:5]:
        x = load_audio(u.wav)
        rec.reset()
        t = clock()
        for i in range(0,len(x),320):
            rec.accept_waveform(x[i:i+320])
            if rec.partial():
                latency.append((min(i+320,len(x))/16000,clock()-t))
                break
        ref = recognize_waveform(rec,x,100000)
        for size in (7, 20, 137):
            r = recognize_waveform(rec,x,size)
            assert (r.score,r.words,r.text) == (ref.score,ref.words,ref.text)
    out.update(latency=latency, samples=[])
    if not seconds:
        paced = []
        for u in load_data_dir("data/dev_small")[:5]:
            rec.reset()
            x = load_audio(u.wav)
            t = clock()
            for i in range(0,len(x),320):
                sleep(max(0,t+min(i+320,len(x))/16000-clock()))
                rec.accept_waveform(x[i:i+320])
                if rec.partial():
                    paced.append(clock()-t)
                    break
        out["paced"] = paced
        dump(out,ROOT/(mode+"_startup.json"))
        return
    rec.reset()
    audio = 0
    d = rec.decoder
    t = clock()
    for u in data:
        x = load_audio(u.wav)
        rec.accept_waveform(x)
        audio += len(x)/16000
        if audio >= 60*len(out["samples"]) or audio >= seconds:
            caches = [d.lp] + ([d.preview.best,d.preview.pause_best] if d.preview else [])
            row = [audio,rss(),peak_rss(),*[c.cache_info().currsize for c in caches]]
            print(row,flush=True)
            out["samples"].append(row)
        if audio >= seconds:
            break
    out.update(words=len(rec.finalize().words),elapsed=clock()-t)
    if d.preview:
        out["exact"] = check(m.tree,d.preview)
    dump(out,ROOT/(mode+".json"))


if __name__ == "__main__":
    run(sys.argv[1],int(sys.argv[2]))
