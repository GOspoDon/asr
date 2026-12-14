"""Text-only coverage probe. Supply proposed paragraphs, one per line."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import re
from e05.common import dump
from ruasr.phonetics.g2p import normalize_text
from .profile import ROOT


def coverage(paragraphs):
    words = Counter()
    sentences = set()
    grams = set()
    for line in paragraphs:
        for text in re.split(r"[.!?]+",line):
            w = normalize_text(text,True)
            if w:
                words.update(w)
                sentences.add(" ".join(w))
                grams.update(zip(w,w[1:],w[2:]))
    if not words:
        raise ValueError("empty probe")
    out = dict(tokens=sum(words.values()),types=len(words),sentences=len(sentences),trigrams=len(grams))
    for k in ("train","golos_full/100","golos_full/train"):
        unseen = set(words)
        unseen_grams = grams.copy()
        shared = set()
        with (Path("data")/k/"text").open(encoding="utf8") as lines:
            for row in lines:
                text = row.split(maxsplit=1)[1].strip().replace("ё","е")
                w = text.split()
                unseen.difference_update(w)
                unseen_grams.difference_update(zip(w,w[1:],w[2:]))
                if text in sentences:
                    shared.add(text)
        out[k] = dict(oov_tokens=sum(words[w] for w in unseen),oov_types=len(unseen),
                      unseen_trigrams=len(unseen_grams),matched_sentences=len(shared))
    return out


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("text",type=Path)
    result = coverage(parser.parse_args().text.read_text(encoding="utf-8-sig").splitlines())
    print(result)
    dump(result,ROOT/"coverage.json")
