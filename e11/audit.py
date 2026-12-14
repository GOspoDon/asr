"""Check source integrity and train/holdout separation before scoring."""
import argparse
from collections import Counter
import json
from pathlib import Path
import tempfile
from urllib.request import urlopen

from e10.filter_lm import keys
from ruasr.storage.experiment import checksum
from .prepare import SOURCES, holdout
from .run import BASE, ROOT

MANIFEST = Path("docs/E11_sources.json")


def verify(download=False):
    data = json.loads(MANIFEST.read_text(encoding="utf8"))
    ROOT.mkdir(exist_ok=True, parents=True)
    for filename, (url, license_id) in SOURCES.items():
        spec = data[filename]
        if spec["license"] != license_id or url != spec["url"]:
            raise ValueError(filename)
        target = ROOT/filename
        if not target.exists() and download:
            with tempfile.TemporaryDirectory(dir=ROOT) as folder:
                part = Path(folder)/filename
                with urlopen(url, timeout=60) as response, part.open("wb") as dst:
                    while block := response.read(1024**2):
                        if dst.tell()+len(block) > 50000000:
                            raise ValueError("unexpected source size")
                        dst.write(block)
                if checksum(part) != spec["sha256"]:
                    raise ValueError(f"{filename} snapshot changed, obtain the pinned export")
                part.rename(target)
        if checksum(target) != spec["sha256"]:
            raise ValueError(f"source hash mismatch for {filename}")


def audit():
    exclude = holdout()
    counts = Counter()
    seen = set()
    with (ROOT/"train.txt").open(encoding="utf8") as train, (ROOT/"credits.tsv").open(encoding="utf8") as credit:
        for i, (line, row) in enumerate(zip(train,credit,strict=True), 1):
            file,uid,author = row.strip().split("\t")
            if file not in SOURCES or not author or not uid:
                raise ValueError(f"missing attribution at {i}")
            normalized = line.strip().replace("ё","е")
            if normalized in seen or any(k in exclude for k in keys(line)):
                raise ValueError(f"duplicate or held-out sequence at {i}")
            seen.add(normalized)
            counts[file] += len(line.split())
    spec = json.loads((ROOT/"sources.json").read_text(encoding="utf8"))
    for filename, digest in spec["outputs"].items():
        if checksum(ROOT/filename) != digest:
            raise ValueError(f"changed {filename}")
    print(len(seen), counts)
    print("Golos100", {p.name:checksum(p) for p in BASE.iterdir() if p.is_file()})


def preview():
    import math
    import random
    from ruasr.language.arpa import ArpaLM, BOS, EOS
    from ruasr.runtime.model import ASRModel
    from .mix import Mixture, MixedPreview

    model = ASRModel.load(str(BASE))
    lm = Mixture(model.lm, ArpaLM.load(str(ROOT/"44537.arpa")))
    index = MixedPreview(model.tree, lm, 10)
    rng = random.Random(42)
    histories = [(BOS,BOS)]
    for part in (lm.general, lm.base):
        histories.extend(rng.sample(list(part.bows[2]),3))
    groups = [index.group[0]] + rng.sample(range(len(index.branches)),200)
    worst = mass = 0.
    for h in histories:
        for g in groups:
            lo,hi,_ = index.branches[g]
            if hi > lo:
                exact = 10*max(lm.logprob(w,h) for w in index.words[lo:hi])
                worst = max(worst, abs(index.best(g,h)-exact))
        mass = max(mass, abs(1-sum(math.exp(lm.logprob(w,h)) for w in index.words+[EOS])))
    print("groups, histories, score delta, mass error", len(set(groups)), len(histories), worst, mass)
    if worst > 1e-8 or mass > 1e-5:
        raise ValueError("mixture check failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    if args.preview:
        preview()
    else:
        verify(args.fetch)
        if not args.fetch:
            audit()
