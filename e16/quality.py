"""Screen long phones and quiet stretches, without treating energy as gold boundaries."""
import csv
import json

import numpy as np
import soundfile as sf

from .prepare import ROOT, SPLITS
from .report import intervals


def quiet_runs(x):
    rms = np.sqrt(np.mean(x[:len(x)//160*160].reshape(-1,160)**2, axis=1))
    quiet = rms < rms.max()*10**(-35/20)
    edges = np.flatnonzero(np.diff(np.r_[False,quiet,False])).reshape(-1,2)
    return [(a/100,b/100) for a,b in edges if b-a >= 30]


def main():
    items = json.loads((ROOT/"items.json").read_text(encoding="utf8"))
    with (ROOT/"review.tsv").open("w",encoding="utf-8-sig",newline="") as out:
        writer = csv.writer(out,delimiter="\t")
        writer.writerow(["clip","phones","max_phone_s","blank_s","quiet_in_phone_s"])
        for ds in SPLITS:
            lengths, blanks, overlaps = [], [], []
            for item in items:
                if item["dataset"] != ds:
                    continue
                key = item["key"]
                path = ROOT/"grids"/(key+".TextGrid")
                if not path.exists():
                    print("missing",key)
                    continue
                x,sr = sf.read(ROOT/"align"/(key+".wav"))
                assert sr == 16000
                pauses = quiet_runs(x)
                durations = []
                overlap = blank = 0.
                for tier,a,b,label in intervals(path.read_text(encoding="utf-8-sig")):
                    if tier != "phones":
                        continue
                    if label:
                        durations.append(b-a)
                        overlap += sum(max(0,min(b,y)-max(a,x0)) for x0,y in pauses)
                    else:
                        blank += b-a
                writer.writerow([key,len(durations),round(max(durations),3),
                                 round(blank,3),round(overlap,3)])
                lengths.extend(durations)
                overlaps.append(overlap)
                blanks.append(blank)
            if lengths:
                print(ds,len(blanks),len(lengths),np.round(np.percentile(lengths,[50,95,100]),3),
                      round(sum(blanks),2),round(sum(overlaps),2),sum(x>=.3 for x in overlaps))


if __name__ == "__main__":
    main()
