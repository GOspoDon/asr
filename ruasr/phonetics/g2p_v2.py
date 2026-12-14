"""Opt-in Russian pronunciation candidates. No change to orthographic keys."""
from .g2p import g2p_word, VOWELS

EXTRA = ["ax","ix"] + [p+"1" for p in VOWELS]
LETTERS = set("аоуыеиэяёю")
NAMES = dict(zip("бвгджзклмнпрстфхцчшщ",
                 "бэ вэ гэ дэ жэ зэ ка эл эм эн пэ эр эс тэ эф ха цэ чэ ша ща".split()))
SPELL = set("тв нтв тнт рбк лдпр стс ржд квн кхл смс мтс ссср тдк втб фк фбр рф мхт бмв бкс".split())
SPECIAL = {"сша":"сэ шэ а","хд":"эйч ди","нба":"эн би эй","мтв":"эм ти ви",
           "смс":"эс эм эс","тв":"тэ вэ","тнт":"тэ эн тэ"}
# Zero-based character offsets. First entry is the fallback.
HOM = {"стоит":(2,3),"дома":(1,3),"замок":(1,3),"дорога":(3,5,1),
       "плачу":(2,4),"мука":(3,1),"атлас":(0,3),"уже":(2,0)}
YO = {"все":"всё","еще":"ещё","счет":"счёт","идет":"идёт","актер":"актёр",
      "берет":"берёт","осел":"осёл","передохнем":"передохнём"}


def project(seq):
    return tuple({"ax":"a","ix":"i"}.get(p,p.rstrip("1")) for p in seq)


def mark(word, pron, position, reduce=True):
    chars = [i for i,c in enumerate(word) if c in LETTERS]
    slots = [i for i,p in enumerate(pron) if p in VOWELS]
    if position not in chars or len(chars)!=len(slots):
        return tuple(pron)
    result = list(pron)
    for i,j in zip(chars,slots):
        if i==position:
            result[j] += "1"
        elif reduce and result[j] in ("a","o","e"):
            soft = j and (pron[j-1].endswith("j") or pron[j-1] in ("ch","sch"))
            if soft:
                result[j] = "ix"
            elif result[j] != "e":
                result[j] = "ax"
    return tuple(result)


def context(words,i):
    """Return candidate index for a strong local cue, otherwise defer to priors."""
    prev = words[i-1] if i else ""
    nxt = words[i+1] if i+1<len(words) else ""
    w = words[i]
    if w=="все":
        if nxt in ("фильмы","серии","каналы","сезоны","песни","люди","они","мы","вы"):
            return 0
        if not nxt or nxt in ("равно","еще","ещё","хорошо","сразу","что","понятно"):
            return 1
    if w=="стоит":
        if prev in ("сколько","дорого","дешево") or nxt in ("ли","посмотреть","купить"):
            return 0
        if prev in ("где","там") or nxt in ("на","у","около"):
            return 1
    if w=="дома":
        if prev in ("эти","новые","все","строить"):
            return 1
        if prev in ("остаться","один","сижу","я"):
            return 0
    if w=="замок":
        if prev in ("дверной","навесной","закрыть","сломался"):
            return 1
        if prev in ("старый","средневековый"):
            return 0
    if w=="берет":
        if prev in ("красный","синий","черный"):
            return 1
        if prev in ("он","она"):
            return 0
    return None


class G2PV2:
    def __init__(self,stress,yo,mfa):
        self.stress,self.yo,self.mfa = stress,yo,mfa

    def variants(self,w):
        if w in SPECIAL or w in SPELL:
            parts = SPECIAL[w].split() if w in SPECIAL else [NAMES[c] for c in w]
            return [tuple(x for s in parts for x in mark(s,g2p_word(s),next(i for i,c in enumerate(s) if c in LETTERS)))]
        base = tuple(g2p_word(w) or ())
        if not base:
            raise ValueError(w)
        j = self.yo.get(w,-1)
        spelling = YO.get(w,w[:j]+"ё"+w[j+1:] if 0<=j<len(w) and w[j]=="е" else w)
        seq = tuple(g2p_word(spelling))
        pos = spelling.index("ё") if "ё" in spelling else self.stress.get(w,-1)
        if w=="все":
            return [mark(w,base,2),mark(spelling,seq,2)]
        if w in HOM:
            return list(dict.fromkeys(mark(w,base,p) for p in HOM[w]))
        variants = [mark(spelling,seq,pos)]
        if spelling!=w:
            variants.append(mark(w,base,self.stress.get(w,pos)))
        else:
            variants.append(mark(w,base,pos,False))
        alt = self.mfa.get(w,())
        if len(alt)==len(base) and alt!=base and all(
                a==b or a+"j"==b or b+"j"==a for a,b in zip(base,alt)):
            variants.append(mark(w,alt,pos))
        return list(dict.fromkeys(variants))
