"""Обучение N-граммной языковой модели (интерполированное сглаживание Кнесера—Нея) и запись в ARPA.

Чистый Python, подходит для корпусов до нескольких миллионов слов. Результат — стандартный ARPA-файл
(backoff), который читает ruasr.arpa.ArpaLM и любые другие инструменты (KenLM, SRILM). Для очень больших
корпусов можно обучить модель KenLM и подставить её ARPA-файл — формат тот же.
"""
from __future__ import annotations

import gzip
import math
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Sequence, Tuple

from ruasr.language.arpa import BOS, EOS

LN10 = math.log(10.0)


class NGramLM:
    def __init__(self, order: int = 3, discount: float = 0.75):
        self.order, self.discount = order, discount
        self.counts: List[Dict[Tuple[str, ...], float]] = [dict() for _ in range(order + 1)]
        self._tot: List[Dict] = []
        self._types: List[Dict] = []
        self._vsize = 1

    @classmethod
    def train(cls, sentences: Iterable[Sequence[str]], order: int = 3, discount: float = 0.75,
              min_count: int = 1, max_vocab: int = 0) -> "NGramLM":
        lm = cls(order, discount)
        raw: List[Counter] = [Counter() for _ in range(order + 1)]
        for sent in sentences:
            if not sent:
                continue
            seq = [BOS] * (order - 1) + list(sent) + [EOS]
            for i in range(order - 1, len(seq)):
                for k in range(1, order + 1):
                    raw[k][tuple(seq[i - k + 1:i + 1])] += 1
        rare = set()
        if min_count > 1:
            rare |= {g[0] for g, c in raw[1].items() if c < min_count and g[0] != EOS}
        if max_vocab > 0:
            words = sorted((c, g[0]) for g, c in raw[1].items() if g[0] != EOS)
            if len(words) > max_vocab:
                rare |= {w for _, w in words[:-max_vocab]}
        if rare:
            for k in range(1, order + 1):
                raw[k] = Counter({g: c for g, c in raw[k].items() if not (set(g) & rare)})
        lm.counts[order] = dict(raw[order])
        for k in range(order - 1, 0, -1):          # младшие порядки: «счётчики продолжения»
            cont: Counter = Counter()
            for g in raw[k + 1]:
                cont[g[1:]] += 1
            lm.counts[k] = dict(cont)
        lm._finalize()
        return lm

    def _finalize(self) -> None:
        self._tot = [dict() for _ in range(self.order + 1)]
        self._types = [dict() for _ in range(self.order + 1)]
        for k in range(1, self.order + 1):
            tot, typ = defaultdict(float), defaultdict(int)
            for g, c in self.counts[k].items():
                tot[g[:-1]] += c
                typ[g[:-1]] += 1
            self._tot[k], self._types[k] = dict(tot), dict(typ)
        self._vsize = max(1, len(self.counts[1]))

    # ------------------------------------------------------------------ вероятности
    def vocab(self) -> List[str]:
        return sorted(g[0] for g in self.counts[1] if g[0] not in (BOS, EOS))

    def logprob(self, word: str, history: Sequence[str] = ()) -> float:
        h = tuple(history)[-(self.order - 1):] if self.order > 1 else ()
        return math.log(max(self._prob(word, h), 1e-12))

    def _prob(self, w: str, h: Tuple[str, ...]) -> float:
        k = len(h) + 1
        tot = self._tot[k].get(h, 0.0)
        if tot <= 0.0:
            return self._prob(w, h[1:]) if h else 1.0 / self._vsize
        lower = self._prob(w, h[1:]) if h else 1.0 / self._vsize
        c = self.counts[k].get(h + (w,), 0.0)
        d = self.discount
        return max(c - d, 0.0) / tot + d * self._types[k][h] / tot * lower

    def sentence_logprob(self, words: Sequence[str]) -> float:
        hist, s = [BOS] * (self.order - 1), 0.0
        for w in list(words) + [EOS]:
            s += self.logprob(w, hist)
            hist = (hist + [w])[-(self.order - 1):] if self.order > 1 else []
        return s

    # ------------------------------------------------------------------ запись ARPA
    def _hist_for(self, h: Tuple[str, ...]) -> Tuple[str, ...]:
        """История для вычисления вероятности записи ARPA: начало фразы дополняется до order-1 символами <s>."""
        if h and h[0] == BOS:
            return (BOS,) * (self.order - 1 - len(h)) + h
        return h

    def write_arpa(self, path: str) -> None:
        N = self.order
        listed: List[set] = [set() for _ in range(N + 2)]
        for k in range(1, N + 1):
            for g in self.counts[k]:
                if not (k >= 2 and g[0] == BOS and g[1] == BOS):       # (<s>,<s>,w) записывается как (<s>,w)
                    listed[k].add(g)
        if any(g[0] == BOS for g in listed[2]):
            listed[1].add((BOS,))
        for k in range(N, 1, -1):                                       # замыкание: контекст каждой n-граммы есть в списке
            for g in list(listed[k]):
                listed[k - 1].add(g[:-1])
        P = lambda g: self.logprob(g[-1], self._hist_for(g[:-1]))       # ln P для записи g
        prob = {k: {g: (-99.0 * math.log(10) if g == (BOS,) else P(g)) for g in listed[k]} for k in range(1, N + 1)}
        # backoff-веса: bow(h) = (1 - Σ P(w|h) по явным w) / (1 - Σ P(w|h[1:]) по тем же w)
        bow = {}
        for k in range(1, N):
            ext: Dict[Tuple[str, ...], List[str]] = defaultdict(list)
            for g in listed[k + 1]:
                ext[g[:-1]].append(g[-1])
            for h, ws in ext.items():
                num = 1.0 - sum(math.exp(prob[k + 1][h + (w,)]) for w in ws)
                den = 1.0 - sum(math.exp(self.logprob(w, self._hist_for(h[1:]))) for w in ws)
                bow[h] = math.log(max(num, 1e-12) / den) if den > 1e-9 else 0.0
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "wt", encoding="utf-8") as f:
            f.write("\\data\\\n")
            for k in range(1, N + 1):
                f.write(f"ngram {k}={len(listed[k])}\n")
            for k in range(1, N + 1):
                f.write(f"\n\\{k}-grams:\n")
                for g in sorted(listed[k]):
                    line = f"{prob[k][g] / LN10:.6f}\t{' '.join(g)}"
                    if g in bow:
                        line += f"\t{bow[g] / LN10:.6f}"
                    f.write(line + "\n")
            f.write("\n\\end\\\n")
