"""Token-weighted G2P review queues. Flags are candidates, not reference errors."""
from collections import Counter, defaultdict
from pathlib import Path
from e05.common import dump
from e06.diagnose import ROOT, MODELS
from ruasr.data.kaldi import read_kv
from ruasr.phonetics.g2p import Lexicon, g2p_word, normalize_text


def audit():
    path = Path(MODELS["Golos100"])
    lex = Lexicon.load(path/"lexicon.txt").prons
    train = Lexicon.load("experiments/E04_Golos100_lexicon.txt").prons
    inv = set((path/"phones.txt").read_text().split())
    freq = Counter()
    pairs = Counter()
    for line in read_kv("data/golos_full/100/text").values():
        words = normalize_text(line)
        freq.update(words)
        pairs.update(zip(words,words[1:]))
    dev = Counter(w for line in read_kv("data/dev/text").values() for w in normalize_text(line))
    groups = defaultdict(list)
    for word, options in lex.items():
        for v in options:
            groups[" ".join(v)].append(word)
    examples = """молоко хорошо погода москве посмотреть включи фильм кино звезды звёзды все всё еще ещё
    счет счёт идет идёт актер актёр тнт тв нтв мтс сша рф втб хд мма стс рен
    замок замка плачу стоит уже атлас мука дорога дома город солнце сердце здравствуйте
    лестница праздник поздно чувство местный частный конечно что сейчас сегодня его когда
    пожалуйста сколько сериалы включить ютуб джой сбер афина салют""".split()
    vowels = set("аоуыэиеёюя")
    flags = {
        "multivowel": lambda w: sum(c in vowels for c in w)>1,
        "yo": lambda w: "ё" in w,
        "no_vowels": lambda w: len(w)>1 and not vowels.intersection(w),
        "cluster": lambda w: any(s in w for s in ("стн","здн","лнц","рдц","вств","стл")),
        "variants": lambda w: len(lex[w])>1,
    }
    queues = {}
    for key, check in flags.items():
        items = [(w,n) for w,n in freq.most_common() if check(w)]
        queues[key] = dict(types=len(items), tokens=sum(n for _,n in items), top=items[:20])
    cross = [(a+" "+b,n) for (a,b),n in pairs.most_common()
             if a[-1] in "бвгджз" and b[0] in (set("бгджз") | vowels)]
    report = dict(tokens=freq.total(), words=len(lex), queues=queues,
                  unmatched=sum(n for w,n in freq.items() if w not in lex),
                  lex_diff=sum(lex.get(w)!=train.get(w) for w in set(train)|set(lex)),
                  g2p_diff=sum(tuple(g2p_word(w) or ()) not in vs for w,vs in lex.items()),
                  invalid=sum(not v or bool(set(v)-inv) for vs in lex.values() for v in vs),
                  collisions=sum(len(ws)>1 for ws in groups.values()), cross=cross[:30],
                  examples={w:[freq[w],dev[w],g2p_word(w)] for w in examples},
                  missing=Counter({w:n for w,n in dev.items() if w not in lex}).most_common(30))
    dump(report,ROOT/"audit.json")
    with (ROOT/"pronunciation.tsv").open("w",encoding="utf8") as f:
        print("word","train","dev","pronunciations",sep="\t",file=f)
        for word,n in freq.most_common():
            print(word,n,dev[word]," | ".join(" ".join(v) for v in lex[word]),sep="\t",file=f)


if __name__ == "__main__":
    audit()
