"""Aggregate only, without exporting any personal speech or references."""
import json
from statistics import median
from .lexicon import ROOT
from .compare import GROUPS


def read(key):
    return json.loads((ROOT/(key+".json")).read_text(encoding="utf8"))


def report():
    for name in ("base",*GROUPS,"combined"):
        data = read(name)
        print(name,round(data["wall"],1))
        for split, result in data["result"].items():
            s = result["stats"]
            affected = sum(r["affected"] for r in result["rows"])
            print(split, f'{s["wer"]:.2%} {s["cer"]:.2%}',s["S"],s["D"],s["I"],affected,s["failed"])
    for split,trials in read("penalty").items():
        for p,s in trials.items():
            print(split,p,f'{s["wer"]:.2%} {s["cer"]:.2%}',s["S"],s["D"],s["I"],s["failed"])
    for row in read("regressions"):
        print(row["id"],round(row["delta"],2),[int(h==row["ref"]) for h in row["outputs"]])
    data = read("forced")
    print("OOV skipped",len(data["skipped"]))
    for key in (*GROUPS,"hom"):
        for split in ("small","valid","mic","target"):
            rows = [r for r in data["rows"] if r["group"]==key and r["split"]==split]
            d = [r["delta"] for r in rows if "delta" in r]
            if d:
                print(key,split,len(rows),len(d),sum(x>0 for x in d),round(median(d),2),
                      sum(r.get("acoustic",0)>0 for r in rows))


if __name__ == "__main__":
    report()
