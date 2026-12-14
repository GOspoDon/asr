"""Audit original text, train lexicon and packaged pronunciations read-only."""
from collections import Counter, defaultdict
from pathlib import Path
from ruasr.data.kaldi import read_kv
from ruasr.phonetics.g2p import g2p_word, normalize_text, Lexicon
from .common import MODELS as ALL_MODELS, OUT, dump

MODELS = {name: ALL_MODELS[name] for name in ("E01", "E02")}


def probe(text):
    return dict(raw=text, normalized=normalize_text(text),
                pronunciations=[g2p_word(w) for w in normalize_text(text)])


def audit():
    OUT.mkdir(parents=True, exist_ok=True)
    data = {}
    counts = {}
    for split in ("train", "dev", "dev_small"):
        raw = read_kv(f"data/{split}/text")
        norm = {k: normalize_text(t) for k, t in raw.items()}
        counts[split] = Counter(w for words in norm.values() for w in words)
        data[split] = dict(changed=[k for k in raw if raw[k] != " ".join(norm[k])],
                           invalid=[k for k, ws in norm.items() if not ws or any(not g2p_word(w) for w in ws)],
                           non_idempotent=[k for k, ws in norm.items() if normalize_text(" ".join(ws)) != ws])
    train = Lexicon.load("experiments/E01_lexicon.txt").prons
    audits = {}
    for name, folder in dict(training="experiments", **MODELS).items():
        path = Path(folder)/("E01_lexicon.txt" if name == "training" else "lexicon.txt")
        inv = set((Path(MODELS.get(name, MODELS["E01"]))/"phones.txt").read_text().split())
        words = Lexicon.load(path).prons
        reverse = defaultdict(list)
        for word, options in words.items():
            for option in options:
                reverse[" ".join(option)].append(word)
        coverage = {}
        for split, freq in counts.items():
            missing = Counter({w: n for w, n in freq.items() if w not in words})
            coverage[split] = dict(tokens=freq.total(), types=len(freq), oov=missing.total(),
                                   missing_types=len(missing), missing=dict(missing.most_common()))
        audits[name] = dict(size=len(words), coverage=coverage,
            empty=[i for i, line in enumerate(path.read_text(encoding="utf8").splitlines(), 1)
                   if line.strip() and not line.startswith("#") and len(line.split()) < 2],
            invalid=[w for w, vs in words.items() if any(not v or set(v)-inv for v in vs)],
            variants={w: v for w, v in words.items() if len(v)>1},
            homophones={p: ws for p, ws in reverse.items() if len(ws)>1},
            g2p_diff=[w for w, vs in words.items() if tuple(g2p_word(w) or ()) not in vs],
            training_diff=sorted(w for w in set(train)|set(words) if train.get(w) != words.get(w)))
    probes = [probe(s) for s in ("Ёлка, елка, всё все!", "лук люк", "яма семья подъезд",
              "код кот", "лодка просьба", "из дома", "на столе", "в школе", "замок молоко",
              "2026 Wi-Fi Сбер-Банк")]
    dump(dict(lexicons=audits, normalization=data, probes=probes), OUT/"audit.json")
    template = OUT/"review500.tsv"
    if template.exists():
        template = OUT/"review500.generated.tsv"
    with template.open("w", encoding="utf8") as f:
        print("word", "count", "train", "E01", "E02", "G2P", "manual", "note", sep="\t", file=f)
        lexicons = [train]+[Lexicon.load(Path(p)/"lexicon.txt").prons for p in MODELS.values()]
        for word, n in counts["train"].most_common(500):
            print(word, n, *[" | ".join(" ".join(v) for v in lex.get(word, [])) for lex in lexicons],
                  " ".join(g2p_word(word) or ()), "", "", sep="\t", file=f)
    for name, a in audits.items():
        print(name, a["size"], len(a["homophones"]), len(a["training_diff"]),
              {s: v["oov"] for s, v in a["coverage"].items()})
