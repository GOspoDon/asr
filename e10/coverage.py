"""Descriptive vocabulary study only. No fitted LM or acoustic updates."""
from collections import Counter
from pathlib import Path
import argparse

from ruasr.phonetics.g2p import Lexicon, normalize_text, is_russian_word
from ruasr.runtime.model import ASRModel
from ruasr.storage.experiment import peak_rss


def counts(path, kaldi=True):
    result = Counter()
    with Path(path).open(encoding="utf-8-sig") as src:
        for line in src:
            result.update(line.split()[1:] if kaldi else normalize_text(line))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph", action="store_true")
    args = parser.parse_args()
    base = "models/E04_Golos100_tri"
    target = Path("experiments/E10/50k.txt")
    if args.graph:
        model = ASRModel.load(base, lexicon_path=str(target))
        print(len(model.lexicon), peak_rss(), len(model.tree.pdf), peak_rss())
        return
    train = counts("data/golos_full/train/text")
    dev = counts("data/dev/text")
    pilot = counts("experiments/E09/pilot.txt", False)
    ranked = [w for w in sorted(train, key=lambda w: (-train[w], w)) if is_russian_word(w)]
    lex = Lexicon.load(base + "/lexicon.txt")
    print(len(train), sum(train.values()), sum(dev.values()), sum(pilot.values()))
    for cap in (0, 50000, 100000, 200000, 500000):
        vocab = set(ranked[:cap] if cap else lex.words())
        print(cap, len(vocab), *[round(100*sum(c[w] for w in vocab)/sum(c.values()), 3)
                                for c in (train, dev, pilot)])
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        expanded = lex.words() + [w for w in ranked if w not in lex][:50000-len(lex)]
        result, bad = Lexicon.build(expanded, lex)
        if bad:
            raise ValueError(bad[:5])
        result.weights.update(lex.weights)
        result.save(str(target))


if __name__ == "__main__":
    main()
