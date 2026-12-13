"""Нормализация текста и G2P (графемы -> фонемы) для русского языка.

Это правиловый G2P нулевого приближения БЕЗ учёта ударения (редукция гласных не моделируется:
акустическая модель «усредняет» ударные и безударные реализации). Что реализовано:
  * смягчение согласных перед е/ё/ю/я/и/ь,  йотация (ёж, семья, объезд);
  * ж/ш/ц всегда твёрдые, ч/щ/й всегда мягкие;  и после ж/ш/ц -> ы;
  * оглушение на конце слова и ассимиляция по глухости/звонкости в группах согласных;
  * ться/тся -> ц, окончания -ого/-его -> -ово/-ево, сч/зч -> щ, непроизносимые согласные (стн, здн ...);
  * словарь частых исключений (что, конечно, сегодня ...).
Любые исключения можно перекрыть пользовательским словарём (формат: «слово ф1 ф2 ...»).
Следующий шаг качества — словарь ударений + редукция гласных (см. README, «Дорожная карта»).
"""
from __future__ import annotations

import re
import math
from typing import Dict, Iterable, List, Optional, Tuple

# ----------------------------------------------------------------------------- нормализация
_PUNCT = re.compile(r"[^\w\s]|_", re.UNICODE)
_RU_WORD = re.compile(r"^[а-яё]+$")


def normalize_text(text: str, yo_to_ye: bool = False) -> List[str]:
    """Нижний регистр, удаление пунктуации -> список токенов. Дефис разделяет слова."""
    t = text.lower().replace("-", " ").replace("—", " ").replace("–", " ")
    if yo_to_ye:
        t = t.replace("ё", "е")
    t = _PUNCT.sub(" ", t)
    return t.split()


def is_russian_word(tok: str) -> bool:
    return bool(_RU_WORD.match(tok))


def tokens_pronounceable(tokens: Iterable[str]) -> bool:
    """False, если есть цифры/латиница: числа и аббревиатуры в v0 не раскрываются."""
    return all(is_russian_word(t) for t in tokens)


# ----------------------------------------------------------------------------- фонемы
VOWELS = ["a", "o", "u", "e", "i", "y"]
_PAIRED = {"б": "b", "в": "v", "г": "g", "д": "d", "з": "z", "к": "k", "л": "l", "м": "m",
           "н": "n", "п": "p", "р": "r", "с": "s", "т": "t", "ф": "f", "х": "h"}
_ALWAYS_HARD = {"ж": "zh", "ш": "sh", "ц": "ts"}
_ALWAYS_SOFT = {"ч": "ch", "щ": "sch", "й": "j"}
_VOWEL_LETTERS = set("аоуэыяюеёи")
_HARD_VOWEL = {"а": "a", "о": "o", "у": "u", "э": "e", "ы": "y"}
_IOT_VOWEL = {"я": "a", "ю": "u", "е": "e", "ё": "o"}

_VOICED_TO_VL = {"b": "p", "v": "f", "g": "k", "d": "t", "zh": "sh", "z": "s"}
_VL_TO_VOICED = {v: k for k, v in _VOICED_TO_VL.items()}
_VOICED_TRIGGER = {"b", "g", "d", "zh", "z"}                       # «в» и сонорные не озвончают
_VOICELESS_TRIGGER = {"p", "f", "k", "t", "sh", "s", "ts", "ch", "h", "sch"}

SIL = "sil"


def phone_inventory() -> List[str]:
    """Фиксированный список фонем (без sil): 6 гласных + твёрдые/мягкие согласные + ж ш ц ч щ й."""
    hard = list(_PAIRED.values())
    soft = [b + "j" for b in hard]
    return VOWELS + hard + soft + list(_ALWAYS_HARD.values()) + list(_ALWAYS_SOFT.values())


def all_phones() -> List[str]:
    """Полный список для акустической модели; индекс 0 — тишина."""
    return [SIL] + phone_inventory()


# ----------------------------------------------------------------------------- исключения
_SPECIAL = {
    "что": "што", "чтобы": "штобы", "чего": "чево", "кого": "ково", "того": "тово", "его": "ево",
    "этого": "этово", "всего": "всево", "него": "нево", "конечно": "конешно", "скучно": "скушно",
    "сегодня": "севодня", "здравствуйте": "здраствуйте", "здравствуй": "здраствуй",
    "солнце": "сонце", "сердце": "сэрце",
}
_G_EXCEPTIONS = {"много", "немного", "строго", "дорого", "убого", "лого", "недорого"}
_CLUSTER_RULES = [("стн", "сн"), ("здн", "зн"), ("стл", "сл"), ("вств", "ств"), ("сч", "щ"), ("зч", "щ")]


def _respell(word: str) -> str:
    if word in _SPECIAL:
        return _SPECIAL[word]
    w = word
    if w.endswith("ться"):
        w = w[:-4] + "ца"
    elif w.endswith("тся"):
        w = w[:-3] + "ца"
    if len(w) >= 5 and (w.endswith("ого") or w.endswith("его")) and w not in _G_EXCEPTIONS:
        w = w[:-2] + "во"
    for a, b in _CLUSTER_RULES:
        w = w.replace(a, b)
    return w


def g2p_word(word: str) -> Optional[List[str]]:
    """Слово (нижний регистр, кириллица) -> список фонем. None, если есть неподдерживаемые символы."""
    if not is_russian_word(word):
        return None
    w = _respell(word)
    items: List[list] = []          # [kind('C'|'V'), base, soft]
    prev = ""
    for ch in w:
        if ch in _HARD_VOWEL:
            items.append(["V", _HARD_VOWEL[ch], False])
        elif ch in _IOT_VOWEL:
            if prev == "" or prev in _VOWEL_LETTERS or prev in "ъь":
                items.append(["C", "j", True])                       # йотация
            elif prev in _PAIRED:
                items[-1][2] = True                                   # смягчаем предыдущий согласный
            items.append(["V", _IOT_VOWEL[ch], False])
        elif ch == "и":
            if prev in ("ж", "ш", "ц"):
                items.append(["V", "y", False])
            else:
                if prev in _PAIRED:
                    items[-1][2] = True
                items.append(["V", "i", False])
        elif ch == "ь":
            if prev in _PAIRED:
                items[-1][2] = True
        elif ch == "ъ":
            pass
        elif ch in _PAIRED:
            items.append(["C", _PAIRED[ch], False])
        elif ch in _ALWAYS_HARD:
            items.append(["C", _ALWAYS_HARD[ch], False])
        elif ch in _ALWAYS_SOFT:
            items.append(["C", _ALWAYS_SOFT[ch], True])
        else:
            return None
        prev = ch

    # ассимиляция по глухости/звонкости справа налево + оглушение на конце слова
    for i in range(len(items) - 1, -1, -1):
        kind, base, soft = items[i]
        if kind != "C":
            continue
        nxt = items[i + 1] if i + 1 < len(items) else None
        if base in _VOICED_TO_VL and (nxt is None or (nxt[0] == "C" and nxt[1] in _VOICELESS_TRIGGER)):
            items[i][1] = _VOICED_TO_VL[base]
        elif base in _VL_TO_VOICED and nxt is not None and nxt[0] == "C" and nxt[1] in _VOICED_TRIGGER:
            items[i][1] = _VL_TO_VOICED[base]

    out: List[str] = []
    paired_bases = set(_PAIRED.values())
    for kind, base, soft in items:
        out.append(base + "j" if (kind == "C" and soft and base in paired_bases) else base)
    return out


# ----------------------------------------------------------------------------- словарь
class Lexicon:
    """Произносительный словарь: слово -> список вариантов (последовательностей фонем)."""

    def __init__(self):
        self.prons: Dict[str, List[Tuple[str, ...]]] = {}
        self.weights = {}
        self.choices = {}
        self.extra_phones = []

    def selected(self, uid, words):
        """Frozen MAP choices for acoustic training, indexed by token position."""
        for i, word in enumerate(words):
            v = self.choices.get((uid, i), 0)
            if not 0 <= v < len(self.prons[word]):
                raise ValueError(f"invalid pronunciation for {uid}/{i}")
            yield word, v

    def log_weight(self, word, variant):
        return math.log(self.weights[word][variant]) if word in self.weights else 0.

    def add(self, word: str, phones: Iterable[str]) -> None:
        p = tuple(phones)
        lst = self.prons.setdefault(word, [])
        if p not in lst:
            lst.append(p)

    def __contains__(self, w: str) -> bool:
        return w in self.prons

    def __len__(self) -> int:
        return len(self.prons)

    def words(self) -> List[str]:
        return sorted(self.prons)

    @classmethod
    def build(cls, words: Iterable[str], user_dict: Optional["Lexicon"] = None) -> Tuple["Lexicon", List[str]]:
        """Словарь для набора слов: пользовательский словарь приоритетнее G2P. Возвращает (лексикон, не_удалось)."""
        lex, bad = cls(), []
        for w in sorted(set(words)):
            if user_dict is not None and w in user_dict:
                for p in user_dict.prons[w]:
                    lex.add(w, p)
                continue
            ph = g2p_word(w)
            if ph:
                lex.add(w, ph)
            else:
                bad.append(w)
        return lex, bad

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            if self.extra_phones:
                print("#@phones", *self.extra_phones, file=f)
            for (uid,i),v in sorted(self.choices.items()):
                print("#@choice", uid, i, v, file=f)
            for w in self.words():
                for i,p in enumerate(self.prons[w]):
                    weight = f"@{self.weights[w][i]} " if w in self.weights else ""
                    f.write(f"{w}\t{weight}{' '.join(p)}\n")

    @classmethod
    def load(cls, path: str) -> "Lexicon":
        """Формат: «слово ф1 ф2 ...»; варианты «слово(2) ...» приводятся к слову."""
        lex = cls()
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if line.startswith("#@phones "):
                    lex.extra_phones = line.split()[1:]
                if line.startswith("#@choice "):
                    _, uid, i, v = line.split()
                    lex.choices[uid,int(i)] = int(v)
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) >= 2:
                    word = re.sub(r"\(\d+\)$", "", parts[0]).lower()
                    if parts[1].startswith("@"):
                        if len(parts)<3:
                            raise ValueError(word)
                        lex.weights.setdefault(word, []).append(float(parts.pop(1)[1:]))
                    lex.add(word, parts[1:])
        for w, probs in lex.weights.items():
            if (len(probs)!=len(lex.prons[w]) or not all(0 < p <= 1 for p in probs)
                    or not math.isclose(sum(probs),1.,abs_tol=1e-8)):
                raise ValueError(f"invalid pronunciation probabilities for {w}")
        return lex
