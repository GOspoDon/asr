"""Evaluate already packed smoke models. Never invokes training."""
from pathlib import Path
from ruasr.cli.main import main
from ruasr.phonetics.g2p import Lexicon
from scripts.recipe import recipe

ROOT = Path("experiments/E08")


def run():
    base = recipe("configs/E08_v1_smoke.json")
    unweighted = Lexicon.load(ROOT/"v2.txt")
    unweighted.weights.clear()
    unweighted.save(ROOT/"unweighted.txt")
    for arm in ("v1","v2","extended"):
        cfg = recipe(f"configs/E08_{arm}_smoke.json")
        cases = {arm:cfg["decoding_lexicon"]}
        if arm=="v1":
            cases["v1_weighted"] = ROOT/"v2.txt"
        if arm=="v2":
            cases.update(v2_original=base["decoding_lexicon"],v2_unweighted=ROOT/"unweighted.txt")
        for key,path in cases.items():
            main(["evaluate","--model",cfg["tri"]["model"],"--data",cfg["dev"],
                  "--decoder","e06","--lexicon",str(path),"--jobs",str(cfg["jobs"]),"--show","0",
                  "--metrics",str(ROOT/(key+".json")),"--out",str(ROOT/(key+".tsv"))])


if __name__=="__main__":
    run()
