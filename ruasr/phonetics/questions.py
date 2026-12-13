"""Russian neighbour sets over the actual G2P inventory."""
from .context import BOUNDARY


def questions(phones):
    vowels = set("aoueiy")
    stressed = {p+"1" for p in vowels} & set(phones)
    reduced = {"ax","ix"} & set(phones)
    vowels |= stressed | reduced
    consonants = set(phones) - vowels - {"sil"}
    soft = {p for p in consonants if p.endswith("j")} | ({"ch", "sch"} & consonants)

    def series(names):
        base = set(names.split())
        return {p for p in consonants if p in base or (p.endswith("j") and p[:-1] in base)}

    sonorants = series("m n l r j")
    voiced = series("b v g d z zh")
    groups = {
        "boundary": {BOUNDARY}, "silence": {"sil"}, "vowel": vowels,
        "consonant": consonants, "soft": soft, "hard": consonants - soft,
        "sonorant": sonorants, "voiced": voiced | sonorants,
        "voiceless": consonants - voiced - sonorants,
        "bilabial": series("p b m"), "labiodental": series("v f"),
        "dental_alveolar": series("t d s z ts n l r"),
        "postalveolar": series("zh sh ch sch"), "palatal": series("j"),
        "velar": series("k g h"), "stop": series("p b t d k g"),
        "fricative": series("v f z s zh sh sch h"), "affricate": series("ts ch"),
        "nasal": series("m n"), "lateral": series("l"), "trill": series("r"),
        "glide": series("j"),
    }
    if stressed or reduced:
        groups.update(stressed=stressed, reduced=reduced, plain=vowels-stressed-reduced,
                      front={"i","i1","e","e1","ix"}, rounded={"o","o1","u","u1"})
    groups.update({"phone_" + p: {p} for p in phones if p != "sil"})
    entries = []
    for side in ("left", "right"):
        for name, members in groups.items():
            ids = [BOUNDARY] if name == "boundary" else [i for i, p in enumerate(phones) if p in members]
            if ids:
                entries.append(dict(side=side, name=name, ids=ids))
    return dict(version=1, phones=list(phones), boundary=BOUNDARY, questions=entries)
