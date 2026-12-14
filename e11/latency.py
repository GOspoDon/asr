"""First visible partial with 100 ms simulated real-time input blocks."""
import argparse
import json
from time import perf_counter

import numpy as np
from ruasr.audio.io import load_audio
from ruasr.data.kaldi import load_data_dir
from .run import recognizer, ROOT


def first(rec, x):
    rec.reset()
    block = rec.sample_rate//10
    ready = 0.
    for start in range(0,len(x),block):
        part = x[start:start+block]
        at = (start+len(part))/rec.sample_rate
        t = perf_counter()
        rec.accept_waveform(part)
        partial = rec.partial()
        ready = max(ready,at)+(perf_counter()-t)
        if partial:
            return at,ready


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("arm",choices=["base","text","mix"])
    parser.add_argument("size",type=int,choices=[44537,50000,100000])
    a = parser.parse_args()
    rec,_ = recognizer(a)
    times = []
    for u in load_data_dir("data/dev_small"):
        t = first(rec, load_audio(u.wav,rec.sample_rate))
        if t:
            times.append(t)
    result = dict(visible=len(times), milliseconds=np.percentile(
        np.array(times)*1000,[50,95],axis=0).tolist() if times else [])
    name = f"{a.arm}-{a.size}"
    print(name,result,flush=True)
    (ROOT/(name+".latency.json")).write_text(json.dumps(result),encoding="utf8")


if __name__ == "__main__":
    main()
