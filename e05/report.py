"""Paired measurements. Reuse existing E05 JSON or decode selected WAVs once per model."""
import argparse
from collections import Counter
from dataclasses import replace, asdict
import json
from pathlib import Path

from ruasr.audio.io import load_audio
from ruasr.data.kaldi import load_data_dir
from ruasr.evaluation.metrics import edit_ops, wer, cer
from .common import OUT, MODELS, dump, emissions, model
from .lexical import analyze


def summarize(rows):
    if not rows:
        raise ValueError("empty evaluation set")
    refs = [r["text"] for r in rows]
    hyps = [r["hypothesis"] for r in rows]
    words = [w for h in hyps for w in h.split()]
    short = Counter(w for w in words if len(w) <= 2)
    s, d, i = (sum(x) for x in zip(*(edit_ops(a.split(), b.split()) for a, b in zip(refs, hyps))))
    n = sum(len(t.split()) for t in refs)
    p = {k: sum(row[k] for row in rows) for k in ("S", "D", "I", "N")}
    missing = sum(len(row["oov"]) for row in rows)
    return dict(records=len(rows), words=n, output_words=len(words), short=short.total(),
                short_words=dict(short.most_common()), CER=cer(refs, hyps), WER=wer(refs, hyps),
                word_ops=dict(S=s, D=d, I=i), PER=sum(p[k] for k in "SDI")/max(1, p["N"]),
                phone_ops=p, OOV=missing/max(1, n), missing=missing)


def publish(folder, results):
    table = ["| Model / mode | CER | WER | PER | OOV | Word S/D/I | Phone S/D/I | Words out | ≤2 chars |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    summary = {}
    expected = None
    for label, rows in results.items():
        keys = [(r["id"], r["text"]) for r in rows]
        if expected is not None and keys != expected:
            raise ValueError("mismatched evaluation records")
        expected = keys
        v = summary[label] = summarize(rows)
        rates = [format(v[k], ".2%") for k in ("CER", "WER", "PER", "OOV")]
        ops = ["/".join(str(v[k][x]) for x in "SDI") for k in ("word_ops", "phone_ops")]
        table.append("| " + " | ".join([label, *rates, *ops, str(v["output_words"]), str(v["short"])]) + " |")
    dump(summary, folder/"summary.json")
    text = "\n".join([f'{len(expected)} utterances. PER uses G2P of reference and lexical output.', "", *table])
    (folder/"summary.md").write_text(text+"\n", encoding="utf8")
    print(text)


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=MODELS, default=["E01", "E02"])
    parser.add_argument("--data", default="data/dev_small")
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--cached", action="store_true", help="read saved base_*_default.json for dev_small")
    parser.add_argument("--penalties", type=float, nargs="+", help="force LM scale 0")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = load_data_dir(args.data, need_text=True)
    if args.ids:
        data = [u for u in data if u.id in args.ids]
        if len(data) != len(set(args.ids)):
            parser.error("unknown ID")
    if not data:
        parser.error("no complete utterances")
    results = {}
    for name in args.models:
        if args.cached:
            if args.penalties or args.ids or args.data != "data/dev_small":
                parser.error("--cached only supports unfiltered dev_small baselines")
            saved = json.loads((OUT/f"base_{name}_default.json").read_text(encoding="utf8"))
            if saved["model"] != name or [(u.id, u.text) for u in data] != [
                    (r["id"], r["text"]) for r in saved["rows"]]:
                parser.error("wrong cached model or references")
            results[name] = saved["rows"]
            continue
        m = model(name)
        settings = {name: m.decoder_cfg}
        if args.penalties:
            settings = {f"{name}_lm0_wp{p:g}": replace(m.decoder_cfg, lm_scale=0., word_penalty=p)
                        for p in args.penalties}
        for key in settings:
            results[key] = []
        for u in data:
            e = emissions(m, load_audio(u.wav))
            for key, cfg in settings.items():
                r = analyze(m, cfg, e, u.text)
                results[key].append(dict(id=u.id, **r))
        for key, cfg in settings.items():
            dump(dict(model=name, data=args.data, config=asdict(cfg), rows=results[key]), args.out/(key+".json"))
        del m
    publish(args.out, results)


if __name__ == "__main__":
    run()
