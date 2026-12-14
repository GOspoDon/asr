"""Evaluate private transcripts and export interval tables, never emit references to MFA ASR."""
import csv
import json
from pathlib import Path
import re

from ruasr.evaluation.metrics import cer, wer, edit_ops
from ruasr.phonetics.g2p import normalize_text
from .prepare import ROOT, SPLITS, ARMS


def intervals(text):
    for tier in re.split(r"item\s*\[\d+\]:",text)[1:]:
        name = re.search(r'name\s*=\s*"([^"]+)"',tier)[1]
        for start,end,label in re.findall(
                r'intervals\s*\[\d+\]:\s*xmin\s*=\s*(\S+)\s*xmax\s*=\s*(\S+)\s*text\s*=\s*"((?:[^"]|"")*)"',tier):
            yield name,float(start),float(end),label.replace('""','"')


def export(folder):
    with (ROOT/"intervals.tsv").open("w",encoding="utf-8-sig",newline="") as out:
        writer = csv.writer(out,delimiter="\t")
        writer.writerow(["clip","tier","start_s","end_s","duration_ms","label"])
        for path in sorted(folder.rglob("*.TextGrid")):
            rows = list(intervals(path.read_text(encoding="utf-8-sig")))
            if not rows:
                raise ValueError(f"expected long TextGrid: {path}")
            for name,start,end,label in rows:
                writer.writerow([path.stem,name,start,end,round((end-start)*1000,2),label])


def metrics(rows,hypotheses,vocab):
    refs = [r["ref"] for r in rows]
    hyps = [" ".join(normalize_text(hypotheses.get(r["key"],""))) for r in rows]
    s,d,i = map(sum,zip(*(edit_ops(a.split(),b.split()) for a,b in zip(refs,hyps))))
    words = [w for line in refs for w in line.split()]
    return dict(wer=100*wer(refs,hyps),cer=100*cer(refs,hyps),S=s,D=d,I=i,
                unknown=sum(w not in vocab for w in words),N=len(words),
                missing=sum(r["key"] not in hypotheses for r in rows))


def main():
    items = json.loads((ROOT/"items.json").read_text(encoding="utf8"))
    if (ROOT/"grids").exists():
        export(ROOT/"grids")
    with (ROOT/"russian.dict").open(encoding="utf8") as f:
        dictionary = {line.split()[0] for line in f if line.strip()}
    for ds in SPLITS:
        words = [w for r in items if r["dataset"] == ds for w in r["ref"].split()]
        print(ds, "dictionary coverage", sum(w in dictionary for w in words), len(words))
    for arm,lex in ARMS.items():
        with open(lex,encoding="utf8") as f:
            vocab = {line.split()[0] for line in f if line.strip()}
        folder = ROOT/arm
        print(arm, "shared keys", len(vocab & dictionary), len(vocab))
        if any(folder.rglob("*.TextGrid")):
            raise ValueError(f"review segmented hypotheses before scoring: {folder}")
        blind = {p.stem:p.read_text(encoding="utf8") for p in folder.rglob("*.lab")}
        cached = {}
        with Path("experiments/E11",arm+".jsonl").open(encoding="utf8") as f:
            for line in f:
                r = json.loads(line)
                cached[r["set"],r["id"]] = r
        for ds in SPLITS:
            rows = [r for r in items if r["dataset"]==ds]
            original = [cached[ds,r["uid"]] for r in rows]
            if [r["ref"] for r in original] != [r["ref"] for r in rows]:
                raise ValueError("changed reference")
            hyp = {r["key"]:h["hyp"] for r,h in zip(rows,original)}
            print(arm,ds,metrics(rows,hyp,vocab),
                  round(sum(h["proc"] for h in original)/sum(h["audio"] for h in original),3))
            if blind:
                print("MFA",metrics(rows,blind,vocab & dictionary))
                if ds == "dev_mic":
                    single = [r for r in rows if len(r["ref"].split()) == 1]
                    for system,outputs in (("Golos100",hyp),("MFA",blind)):
                        hits = sum(" ".join(normalize_text(outputs.get(r["key"], ""))) == r["ref"]
                                   for r in single)
                        print(system, "single-word exact", hits, len(single))
                if ds == "dev_general":
                    rest = [r for r in rows if r["key"] != "clip0030"]
                    print("excluding clip0030 WER",metrics(rest,hyp,vocab)["wer"],
                          metrics(rest,blind,vocab & dictionary)["wer"])


if __name__ == "__main__":
    main()
