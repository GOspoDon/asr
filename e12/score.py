"""Matched E06 decoding on held-out data only."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

import numpy as np
from e05.common import phones, errors, summary
from e05.loop import PhoneLoop, prior
from e06.phones import shared_graph
from e11.report import measure
from ruasr.audio.io import load_audio
from ruasr.data.kaldi import load_data_dir
from ruasr.features.frontend import FeatureExtractor
from ruasr.language.arpa import ArpaLM
from ruasr.phonetics.g2p import normalize_text
from ruasr.runtime.model import ASRModel, recognize_waveform
from ruasr.storage.triphone import load_tied
from .source import DATA, ROOT, save, read

MODELS = dict(E02="models/tri_v1", Golos100="models/E04_Golos100_tri", Vox="models/E12_tri")
SETS = dict(small=Path("data/dev_small"), mic=Path("data/dev_mic"),
            general=Path("data/dev_general"), vox=DATA/"dev")


def init(arm, language):
    global rec
    lex = dict(golos=MODELS["Golos100"]+"/lexicon.txt", text="experiments/E11/100000.txt", own=None)
    model = ASRModel.load(MODELS[arm],lexicon_path=lex[language])
    if language != "own":
        file = "experiments/E11/100000.arpa" if language == "text" else MODELS["Golos100"]+"/lm.arpa.gz"
        model.lm = ArpaLM.load(file)
    if set(model.lexicon.words()) != set(model.lm.vocab()):
        raise ValueError("unmatched vocabulary")
    rec = model.recognizer(mode="e06")


def decode(u):
    ref = " ".join(normalize_text(u.text))
    r = recognize_waveform(rec,load_audio(u.wav,rec.sample_rate))
    return dict(uid=u.id,ref=ref,hyp=r.text,proc=r.proc_sec,audio=r.audio_sec,final=r.stats["final_s"],
                block=r.stats["peak_block_s"],failed=not np.isfinite(r.score).item(),
                unknown=sum(w not in rec.model.lexicon for w in ref.split()))


def silence():
    quiet = np.zeros(2*rec.sample_rate, dtype=np.float32)
    empty = recognize_waveform(rec,np.tile(quiet,5))
    pauses = 0
    for u in load_data_dir(str(SETS["small"]))[:8]:
        x = load_audio(u.wav)
        t = len(x)/rec.sample_rate
        r = recognize_waveform(rec,np.concatenate([x,quiet,x]))
        pauses += sum(t+.25 < end < t+1.75 for _,end in r.words)
    return dict(silence_words_10s=len(empty.text.split()),ends_in_eight_pauses=pauses)


def compare(arm, language):
    folder = ROOT/"eval"/(arm+"-"+language)
    folder.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(4,initializer=init,initargs=(arm,language)) as pool:
        if not (folder/"silence.json").exists():
            save(folder/"silence.json",pool.submit(silence).result())
        for name,path in SETS.items():
            dest = folder/(name+".json")
            if dest.exists():
                continue
            start = time.monotonic()
            rows = load_data_dir(str(path),need_text=True)
            data = []
            for i in range(0,len(rows),64):
                part = rows[i:i+64]
                cache = folder/f"{name}-{i}.json"
                if not cache.exists():
                    save(cache,list(pool.map(decode,part)))
                batch = read(cache)
                if [(r["uid"],r["ref"]) for r in batch] != [(u.id," ".join(normalize_text(u.text))) for u in part]:
                    raise ValueError("changed evaluation data")
                data.extend(batch)
            if not data:
                raise ValueError(name)
            m = measure(data)
            m["oov"] = sum(r["unknown"] for r in data)/m["N"]
            m["wall_s_this_run"] = time.monotonic()-start
            save(dest,m)
            print(folder.name,name,m["wer"],m["cer"],flush=True)


def loop():
    models = {k:load_tied(v) for k,v in MODELS.items()}
    a,b,c = [v[0] for v in models.values()]
    if not a.phones == b.phones == c.phones:
        raise ValueError("phone inventory")
    shared = sorted(shared_graph(shared_graph(a.contexts,b.contexts),c.contexts))
    if not shared:
        raise ValueError("no shared graph")
    result = dict(contexts=len(shared))
    for k,(am,_,cfg,cmn) in models.items():
        ids = {tuple(ctx):i for i,ctx in enumerate(am.contexts)}
        idx = [ids[x] for x in shared]
        am.contexts = am.contexts[idx]
        am.bank.pdf_ids = am.bank.pdf_ids[idx]
        am.bank.transition_ids = am.bank.transition_ids[idx]
        decoder = PhoneLoop(am,prior(am.phones),0.)
        fe = FeatureExtractor(cfg,cmn)
        scorer = am.scorer()
        result[k] = {}
        for ds in ("vox","small"):
            rows = load_data_dir(str(SETS[ds]),need_text=True)[:16]
            stats = []
            for u in rows:
                e = scorer.log_likelihoods(fe.extract(load_audio(u.wav))).astype(float)
                stats.append(errors(phones(u.text),decoder.decode(e)["hypothesis"]))
            m = summary(stats)
            m.pop("confusion")
            result[k][ds] = m
    save(ROOT/"phones.json",result)


def report():
    lines = ["# E12", "", "model | set | WER % | CER % | OOV % | S/D/I | common | forms | RTF | failed",
             "---|---|---:|---:|---:|---|---|---|---:|---:"]
    for folder in sorted((ROOT/"eval").iterdir()):
        for ds in SETS:
            m = read(folder/(ds+".json"))
            lines.append(f"{folder.name}|{ds}|{m['wer']:.2f}|{m['cer']:.2f}|{100*m['oov']:.2f}|"
                         f"{m['S']}/{m['D']}/{m['I']}|{m['common']}|{m['forms']}|{m['rtf']:.3f}|{m['failed']}")
    lines.extend(["","Common and forms show correct and total. Processing RTF sums utterance times.",
                  "", "## Silence and pauses",""])
    for folder in sorted((ROOT/"eval").iterdir()):
        lines.append(f"- {folder.name} {read(folder/'silence.json')}")
    lines.extend(["","## Phone Loop","",json.dumps(read(ROOT/"phones.json"))])
    (ROOT/"report.md").write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__ == "__main__":
    import sys
    if sys.argv[1] == "phones":
        loop()
    else:
        compare(*sys.argv[1:])
