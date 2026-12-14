"""Filter independent UTF-8 sentence streams before vocabulary selection."""
import argparse
from hashlib import sha256
from pathlib import Path
import re

from ruasr.phonetics.g2p import normalize_text
from .general import PROMPTS


def keys(line):
    words = normalize_text(line, yo_to_ye=True)
    yield tuple(words)
    for i in range(len(words)-4):
        yield tuple(words[i:i+5])


def blocked(texts):
    return {key for text in texts for sentence in re.split(r"[.!?…]+", text) + [text]
            for key in keys(sentence) if key}


def references(paths):
    for category, prompt in PROMPTS:
        if category != "free":
            yield prompt
    for path in paths:
        with path.open(encoding="utf-8-sig") as src:
            for line in src:
                yield line.split(maxsplit=1)[1]


def clean(lines, exclude):
    seen = set()
    for line in lines:
        for sentence in re.split(r"[.!?…]+", line):
            words = normalize_text(sentence)
            if not words or any(k in exclude for k in keys(sentence)):
                continue
            text = " ".join(words)
            fingerprint = sha256(text.encode()).digest()
            if fingerprint not in seen:
                seen.add(fingerprint)
                yield text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--holdout", type=Path, action="append", default=[])
    args = parser.parse_args()
    paths = [Path("data", name, "text") for name in
             ("dev", "dev_small", "dev_mic", "dev_general", "test", "golos_full/test")]
    paths = [p for p in paths if p.exists()] + args.holdout
    if any(args.text.samefile(p) for p in paths):
        parser.error("held-out input")
    exclude = blocked(references(paths))
    with args.text.open(encoding="utf-8-sig") as src, args.out.open("x", encoding="utf8") as dst:
        for sentence in clean(src, exclude):
            print(sentence, file=dst)


if __name__ == "__main__":
    main()
