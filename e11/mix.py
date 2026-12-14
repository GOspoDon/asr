"""Exact probability interpolation and an E06-compatible lookahead index."""
from bisect import bisect_left
from collections import defaultdict
from math import exp, log

from ruasr.decoding.lookahead import Preview
from ruasr.language.arpa import BOS


class Mixture:
    order = 3

    def __init__(self, golos, general):
        if golos.order != 3 or general.order != 3:
            raise ValueError("two trigrams required")
        self.base, self.general = golos, general

    def logprob(self, word, history=()):
        # The original distribution has zero mass on newly introduced forms.
        p = exp(self.general.logprob(word, history))
        if (word,) in self.base.probs[1]:
            p += exp(self.base.logprob(word, history))
        return log(.5*p)


class MixedPreview(Preview):
    """Retain the DFS intervals and caches used by E06.

    Explicit successors of either LM require an exact mixture lookup. For all
    remaining words, each term is its unigram times a history-specific backoff.
    The larger multiplier bounds their sum in mixed unigram order.
    """
    def __init__(self, tree, lm, scale):
        super().__init__(tree, lm, scale)
        if scale <= 0 or any(self.priors):
            raise ValueError("requires positive scale and unweighted G2P v1")
        pos = {w:i for i,w in enumerate(self.words)}
        if len(pos) != len(self.words):
            raise ValueError("one pronunciation per word required")
        index = defaultdict(list)
        for part in (lm.base, lm.general):
            for d in part.probs[2:]:
                for key in d:
                    if key[-1] in pos:
                        index[key[:-1]].append(pos[key[-1]])
        for ids in index.values():
            ids.sort()
        self.index = dict(index)

    def _best(self, group, h):
        lo, hi, order = self.branches[group]
        if not order:
            return -float("inf")
        if not h:
            return self.unigram[order[0]]
        if len(order) == 1:
            return self.scale*self.lm.logprob(self.words[order[0]], h)
        if h == (BOS,BOS):
            h = (BOS,)
        original = h
        best = -float("inf")
        seen = set()
        left = right = 0.
        while h:
            ids = self.index.get(h, ())
            for i in ids[bisect_left(ids, lo):bisect_left(ids, hi)]:
                if i not in seen:
                    best = max(best, self.scale*self.lm.logprob(self.words[i], original))
                    seen.add(i)
            left += self.lm.base.bows[len(h)].get(h, 0.)
            right += self.lm.general.bows[len(h)].get(h, 0.)
            h = h[1:]
        bound = self.scale*max(left, right)
        for i in order:
            if self.unigram[i]+bound < best-1e-10:
                break
            if i not in seen:
                best = max(best, self.scale*self.lm.logprob(self.words[i], original))
        return best
