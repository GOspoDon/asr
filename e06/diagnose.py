"""Re-score saved hypotheses. No decoding or modification of model files."""
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

from e05.common import dump, emissions, MODELS as BASE_MODELS
from ruasr.runtime.model import ASRModel
from e05.lexical import constrained
from ruasr.audio.io import load_audio
from ruasr.data.kaldi import read_kv
from ruasr.evaluation.metrics import edit_ops, wer, cer
from ruasr.config import DecoderConfig, to_dict

ROOT = Path("experiments/E06")
MODELS = dict(BASE_MODELS, G100mono="models/E04_Golos100_mono")


def baseline(name, split):
    stem = ROOT/(split+"_"+Path(MODELS[name]).name)
    scores, tsv = stem.with_suffix(".json"), stem.with_suffix(".tsv")
    if split == "dev" and name != "G100mono" and not scores.exists():
        if name == "Golos100":
            base = Path("experiments/E04_Golos100_tri")
            scores, tsv = base/"evaluation.json", base/"hypotheses.tsv"
        else:
            stem = Path("experiments/E03")/("mono" if name == "E01" else "tri")
            scores, tsv = stem.with_suffix(".json"), stem.with_suffix(".tsv")
    stats = json.loads(scores.read_text(encoding="utf8"))
    data = [s.split("\t") for s in tsv.read_text(encoding="utf8").splitlines()]
    refs = read_kv(f"data/{split}/text")
    if (len(data) != len(refs) or {k:ref for k,ref,_ in data} != refs
            or stats["decoder"] != to_dict(DecoderConfig())):
        raise ValueError(f"baseline mismatch {tsv}")
    r, h = [x[1] for x in data], [x[2] for x in data]
    if abs(stats["wer"]-wer(r,h)) > 1e-10 or abs(stats["cer"]-cer(r,h)) > 1e-10:
        raise ValueError(tsv)
    stats["SDI"] = list(map(sum,zip(*(edit_ops(a.split(), b.split()) for a,b in zip(r,h)))))
    return stats, data


def classify(m, path, ref, hyp):
    if ref == hyp:
        return dict(category="correct")
    if any(w not in m.lexicon for w in ref.split()):
        return dict(category="oov")
    if not hyp:
        return dict(category="no_final")
    e = emissions(m, load_audio(path))
    a,b = [constrained(m, m.decoder_cfg, e, text.split()) for text in (ref,hyp)]
    if not (a["reachable"] and b["reachable"]):
        return dict(category="unreachable")
    delta = {k:v-b["components"][k] for k,v in a["components"].items()}
    total = sum(delta.values())
    if total > 1e-6:
        reason = "search"
    elif abs(total) <= 1e-6:
        reason = "tie"
    elif total-delta["lm"] > 1e-6:
        reason = "lm_flip"
    else:
        reason = "pre_lm"
    return dict(category=reason, delta=delta, total=total,
                acoustic_loss=delta["acoustic"] < -1e-6)


def diagnose(name, splits):
    m = ASRModel.load(MODELS[name])
    for split in splits:
        start = perf_counter()
        _, data = baseline(name,split)
        wav = read_kv(f"data/{split}/wav.scp")
        rows = [dict(id=k, ref=r, hyp=h, **classify(m,wav[k],r,h)) for k,r,h in data]
        counts = Counter(r["category"] for r in rows)
        losses = sum(bool(r.get("acoustic_loss")) for r in rows)
        print(name, split, counts, losses, flush=True)
        dump(dict(counts=counts, acoustic_loss=losses, seconds=perf_counter()-start, rows=rows),
             ROOT/f"forced_{name}_{split}.json")


if __name__ == "__main__":
    extra = ["dev_mic"] if Path("data/dev_mic/wav.scp").is_file() else []
    for key in ("E01","E02","G100mono","Golos100"):
        diagnose(key, ["dev_small"] if key != "Golos100" else ["dev_small", *extra, "dev"])
