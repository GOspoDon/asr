"""Local-only experimental lexicons. External inputs and attribution in docs/E07.md."""
from collections import Counter
import gzip
from pathlib import Path
from e05.common import dump
from ruasr.data.kaldi import read_kv
from ruasr.phonetics.g2p import Lexicon, g2p_word, VOWELS, phone_inventory

ROOT = Path("experiments/E07")
BASE = Path("models/E04_Golos100_tri/lexicon.txt")
IPA = dict(zip("a æ ɐ ə o ɵ e ɛ i ɪ ɨ u ʉ ʊ".split(), "aaaaooeeiiyuuu"))
IPA.update(dict(zip("c ɟ ɡ ɣ x ç ɫ ʎ ɲ ʂ ʐ ɕ ʑ tɕ tʂ ts tsʲ".split(),
                    "kj gj g g h hj l lj nj sh zh sch zh ch ch ts ts".split())))
IPA.update({"dz":"d z", "dzʲ":"dj zj", "dʐ":"d zh"})
ABBR = dict(тв="тэ вэ", нтв="эн тэ вэ", тнт="тэ эн тэ", втб="вэ тэ бэ", квн="ка вэ эн",
            мтс="эм тэ эс", рф="эр эф", сша="сэ шэ а", стс="эс тэ эс", мма="эм эм а",
            хд="эйч ди", ссср="эс эс эс эр", ржд="эр жэ дэ", днк="дэ эн ка",
            сми="сми", нба="эн би эй", кхл="ка ха эл", лдпр="эл дэ пэ эр")
HOM = set("стоит дома замок плачу атлас мука дорога уже все".split())
V = set("аоуыэиеёюя")
INVENTORY = set(phone_inventory())


def convert(p):
    p = p.replace("̪","").rstrip("ː")
    phones = IPA.get(p,p.replace("ʲ","j")).split()
    if not set(phones) <= INVENTORY:
        raise ValueError(p)
    return phones


def table(name, lex):
    result = {}
    with gzip.open(ROOT/(name+".gz"),"rt",encoding="utf8") as f:
        for line in f:
            w, pos = line.split()
            if w in lex and pos.isdigit():
                result[w] = int(pos)-1
    return result


def reduce_vowels(w, pron, pos):
    if not 0 <= pos < len(w) or w[pos] not in V:
        return pron
    indices = [i for i,c in enumerate(w) if c in V]
    slots = [i for i,p in enumerate(pron) if p in VOWELS]
    if len(indices) != len(slots):
        return pron
    alt = list(pron)
    for i,j in zip(indices,slots):
        if i != pos:
            if alt[j] == "o":
                alt[j] = "a"
            elif alt[j] == "e" and j and alt[j-1].endswith("j"):
                alt[j] = "i"
    return tuple(alt)


def main():
    lex = Lexicon.load(BASE)
    freq = Counter(w for line in read_kv("data/golos_full/100/text").values() for w in line.split())
    stress, yo = [table(k,lex) for k in ("stress","yo")]
    yo_source = len(yo)
    yo.update({w:w.index("е") for w in ("все","счет","актер","пойдет")})
    yo["еще"] = 2
    mfa = {}
    with (ROOT/"russian.dict").open(encoding="utf8") as f:
        for line in f:
            w, *scores, pron = line.strip().split("\t")
            prob = scores[0] if scores else 0
            ps = pron.split()
            if "spn" in ps:
                continue
            mapped = tuple(x for p in ps for x in convert(p))
            key = w.replace("ё","е")
            if key in lex and float(prob) > mfa.get(key,(-1,))[0]:
                mfa[key] = (float(prob),mapped)
    changes = {k:{} for k in ("abbr","yo","stress","soft")}
    for w, (p,) in lex.prons.items():
        if w in ABBR:
            changes["abbr"][w] = tuple(x for part in ABBR[w].split() for x in g2p_word(part))
        j = yo.get(w,-1)
        if 0 <= j < len(w) and w[j]=="е":
            changes["yo"][w] = tuple(g2p_word(w[:j]+"ё"+w[j+1:]))
        alt = reduce_vowels(w,p,stress.get(w,-1))
        if alt != p:
            changes["stress"][w] = alt
        if w in mfa:
            q = mfa[w][1]
            if p != q and len(p)==len(q) and all(a==b or a+"j"==b or b+"j"==a for a,b in zip(p,q)):
                changes["soft"][w] = q
    report = dict(mfa=len(mfa),stress=len(stress),yo_source=yo_source,yo=len(yo),tokens=sum(freq.values()),variants={})
    for k in [*changes,"combined"]:
        out = Lexicon.load(BASE)
        for group in (changes.values() if k=="combined" else [changes[k]]):
            for w,p in group.items():
                assert set(p) <= INVENTORY
                out.add(w,p)
        changed = [w for w in out.prons if len(out.prons[w])>1]
        report["variants"][k] = [len(changed),sum(freq[w] for w in changed),Counter(len(out.prons[w]) for w in changed)]
        out.save(ROOT/(k+".txt"))
    dump(report,ROOT/"coverage.json")
    print(report)


if __name__ == "__main__":
    main()
