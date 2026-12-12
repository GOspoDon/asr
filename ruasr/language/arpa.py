"""Чтение N-граммной модели в стандартном формате ARPA (backoff Каца; .arpa или .arpa.gz).

Вероятности в файле — log10, внутри хранятся как натуральные логарифмы. Подходят модели KenLM, SRILM,
а также наши (команда `lm`). Для слов вне словаря модели возвращается <unk> (если есть) или -23.
"""
from __future__ import annotations

import gzip
import math
from typing import Dict, List, Sequence, Tuple

BOS, EOS = "<s>", "</s>"


class ArpaLM:
    UNK_LOGPROB = -23.0

    def __init__(self, order: int, probs: List[Dict[Tuple[str, ...], float]], bows: List[Dict[Tuple[str, ...], float]]):
        self.order, self.probs, self.bows = order, probs, bows

    @classmethod
    def load(cls, path: str) -> "ArpaLM":
        opener = gzip.open if path.endswith(".gz") else open
        probs: List[Dict] = [dict()]
        bows: List[Dict] = [dict()]
        k = 0
        ln10 = math.log(10.0)
        with opener(path, "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if line.startswith("\\"):
                    if line == "\\end\\":
                        break
                    if line.endswith("-grams:"):
                        k = int(line[1:line.index("-")])
                        while len(probs) <= k:
                            probs.append(dict())
                            bows.append(dict())
                    continue
                if line.startswith("ngram "):
                    n = int(line.split("=")[0].split()[1])
                    while len(probs) <= n:
                        probs.append(dict())
                        bows.append(dict())
                    continue
                if k == 0:
                    continue
                parts = line.split()
                if len(parts) < k + 1:
                    continue
                gram = tuple(parts[1:1 + k])
                probs[k][gram] = float(parts[0]) * ln10
                if len(parts) > k + 1:
                    bows[k][gram] = float(parts[k + 1]) * ln10
        order = max((i for i in range(1, len(probs)) if probs[i]), default=0)
        if order == 0:
            raise ValueError(f"{path}: не найдено ни одной n-граммы (это не ARPA?)")
        return cls(order, probs[:order + 1], bows[:order + 1])

    def logprob(self, word: str, history: Sequence[str] = ()) -> float:
        """ln P(word | history); history — предыдущие слова, ближайшее последним. Для начала фразы: (<s>,)."""
        h = tuple(history)[-(self.order - 1):] if self.order > 1 else ()
        while len(h) >= 2 and h[0] == BOS and h[1] == BOS:      # (<s>,<s>) == (<s>,) в ARPA
            h = h[1:]
        bow_sum = 0.0
        while True:
            p = self.probs[len(h) + 1].get(h + (word,))
            if p is not None:
                return bow_sum + p
            if not h:
                break
            bow_sum += self.bows[len(h)].get(h, 0.0)
            h = h[1:]
        unk = self.probs[1].get(("<unk>",))
        return bow_sum + (unk if unk is not None else self.UNK_LOGPROB)

    def vocab(self) -> List[str]:
        skip = {BOS, EOS, "<unk>", "<UNK>", "[unk]"}
        return sorted(g[0] for g in self.probs[1] if g[0] not in skip)

    def top_words(self, n: int) -> List[str]:
        """n самых вероятных слов по униграммам."""
        v = set(self.vocab())
        ws = sorted(((p, g[0]) for g, p in self.probs[1].items() if g[0] in v), reverse=True)
        return [w for _, w in ws[:n]]


def load_lm(path: str) -> ArpaLM:
    return ArpaLM.load(path)
