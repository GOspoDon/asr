"""Paired dictionary and penalty experiments, using only dev data."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
from time import perf_counter
from e05.common import model, dump, MODELS
from e06.search import metrics
from ruasr.audio.io import load_audio
from ruasr.data.kaldi import load_data_dir
from ruasr.runtime.model import ASRModel, recognize_waveform
from .lexicon import ROOT

GROUPS = ("abbr","yo","stress","soft")


def sets():
    small = load_data_dir("data/dev_small",need_text=True)
    ids = {u.id for u in small}
    dev = sorted(load_data_dir("data/dev",need_text=True),
                 key=lambda u: sha256(("E06-42-"+u.id).encode()).digest())
    valid = [u for u in dev if u.id not in ids][88:136]
    mic = sorted(load_data_dir("data/dev_mic",need_text=True),key=lambda u:u.id)
    return dict(small=small, valid=valid, mic=mic)


def evaluate(name):
    t = perf_counter()
    path = None if name == "base" else ROOT/(name+".txt")
    m = ASRModel.load(MODELS["Golos100"],lexicon_path=path)
    cfg = m.decoder_cfg.preset("e06")
    rec = m.recognizer(cfg)
    result = {}
    for key, data in sets().items():
        rows = []
        for u in data:
            x = load_audio(u.wav)
            h = recognize_waveform(rec,x)
            rows.append(dict(id=u.id,ref=u.text,hyp=h.text,seconds=h.proc_sec,audio=h.audio_sec,
                             failed=int(not h.words),oov=sum(w not in m.lexicon for w in u.text.split()),
                             affected=sum(len(m.lexicon.prons.get(w,()))>1 for w in u.text.split())))
        result[key] = dict(stats=metrics(rows),rows=rows)
        print(name,key,metrics(rows)["wer"],flush=True)
    dump(dict(result=result,wall=perf_counter()-t), ROOT/(name+".json"))


def penalty():
    m = model("Golos100")
    data = sets()["mic"]
    results = {}
    for key,rows in [("tune",data[::2]),("hold",data[1::2])]:
        trials = {}
        for p in ([0,-5,-10,-20,-30] if key=="tune" else sorted({0,chosen})):
            rec = m.recognizer(replace(m.decoder_cfg.preset("e06"),word_penalty=p))
            batch = []
            for u in rows:
                h = recognize_waveform(rec,load_audio(u.wav))
                batch.append(dict(ref=u.text,hyp=h.text,seconds=h.proc_sec,audio=h.audio_sec,
                                  failed=int(not h.words),oov=sum(w not in m.lexicon for w in u.text.split())))
            trials[p] = metrics(batch)
        if key == "tune":
            chosen = min(trials,key=lambda p:(trials[p]["wer"],trials[p]["I"],abs(p)))
        results[key] = trials
    dump(results,ROOT/"penalty.json")


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(evaluate,["base",*GROUPS,"combined"]))
    penalty()
