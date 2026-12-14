"""Sample Russian training sentences independently of all evaluation scores."""
import bz2
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re

from e10.filter_lm import blocked, references, keys
from ruasr.phonetics.g2p import Lexicon, normalize_text, is_russian_word, g2p_word
from ruasr.storage.experiment import checksum
from .run import BASE, ROOT

SOURCES = {"rus.bz2": ("https://downloads.tatoeba.org/exports/per_language/rus/rus_sentences_detailed.tsv.bz2",
                        "CC-BY-2.0-FR")}
for part in "abcde":
    SOURCES[part+".conllu"] = (
        "https://raw.githubusercontent.com/UniversalDependencies/UD_Russian-Taiga/r2.17/"
        f"ru_taiga-ud-train-{part}.conllu", "CC-BY-SA-4.0")


def records(file):
    if file.endswith("bz2"):
        with bz2.open(ROOT/file, "rt", encoding="utf8") as src:
            for line in src:
                uid, lang, phrase, author, *_ = line.rstrip("\n").split("\t")
                if lang == "rus" and author and author != "\\N":
                    yield uid, author, phrase
    else:
        with (ROOT/file).open(encoding="utf8") as src:
            for line in src:
                if line.startswith("# sent_id = "):
                    uid = line.split(" = ", 1)[1].strip()
                if line.startswith("# text = "):
                    yield uid, "UD Russian Taiga", line[9:].strip()


def holdout():
    paths = [Path("data", name, "text") for name in
             ("dev", "dev_small", "dev_mic", "dev_general", "test", "golos_full/test")]
    pilot = Path("experiments/E09/pilot.txt")
    lines = list(references([p for p in paths if p.exists()]))
    if pilot.exists():
        lines.extend(pilot.read_text(encoding="utf8").splitlines())
    return blocked(lines)


def valid(phrase, exclude):
    if re.search("[0-9A-Za-z@#]|[!?…] +[А-ЯЁ]|[.] +[А-ЯЁ]", phrase):
        return
    words = normalize_text(phrase)
    if not 3 <= len(words) <= 24 or not all(is_russian_word(w) for w in words):
        return
    if not any(k in exclude for k in keys(phrase)):
        return " ".join(words)


def main():
    exclude = holdout()
    seen = set()
    rng = random.Random(42)
    manifest = {}
    counts = Counter()
    with (ROOT/"train.txt").open("w", encoding="utf8") as dst, (ROOT/"credits.tsv").open("w", encoding="utf8") as credits:
        for file, (url, license_id) in SOURCES.items():
            limit = 100000 if file.endswith("bz2") else 14000
            n = 0
            sample = []
            for uid, author, phrase in records(file):
                line = valid(phrase, exclude)
                if not line:
                    continue
                key = hashlib.sha256(line.replace("ё","е").encode()).digest()
                if key in seen:
                    continue
                seen.add(key)
                n += 1
                j = len(sample) if n <= limit else rng.randrange(n)
                row = uid, author, line
                if n <= limit:
                    sample.append(row)
                elif j < limit:
                    sample[j] = row
            for uid, author, line in sample:
                print(line, file=dst)
                print(file, uid, author, sep="\t", file=credits)
                counts.update(line.split())
            manifest[file] = dict(url=url, license=license_id, sha256=checksum(ROOT/file),
                                  eligible=n, kept=len(sample))
            print(file, n, len(sample), len(counts), flush=True)
    base = Lexicon.load(BASE/"lexicon.txt")
    extra = [w for w in sorted(counts, key=lambda w: (-counts[w], w)) if w not in base and g2p_word(w)]
    for size in (50000, 100000):
        lex, bad = Lexicon.build(base.words()+extra[:size-len(base)], base)
        if bad or len(lex) != size or any(lex.prons[w] != p for w,p in base.prons.items()):
            raise ValueError((size, len(lex), bad[:3]))
        lex.save(ROOT/f"{size}.txt")
    manifest.update(seed=42, tokens=sum(counts.values()), types=len(counts), additions=len(extra),
                    outputs={k:checksum(ROOT/k) for k in ["train.txt","credits.tsv","50000.txt","100000.txt"]})
    (ROOT/"sources.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
