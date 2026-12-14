"""Exact history-conditioned maxima over reachable lexical completions."""
from bisect import bisect_left
from collections import defaultdict
from functools import lru_cache

from ruasr.language.arpa import ArpaLM, BOS, EOS


def get_preview(tree, lm, scale):
    # A model owns its trie; reuse the index across short utterances.
    old = getattr(tree, "_preview", None)
    if old is None or old.lm is not lm or old.scale != scale:
        tree._preview = Preview(tree, lm, scale)
    return tree._preview


class Preview:
    """Represent a subtree by a contiguous DFS interval of word occurrences.

    For ARPA, only explicit successors can change unigram order. Visit those
    from longest to shortest history, then take the best remaining unigram.
    A lower-order probability for a shadowed word is never a candidate.
    """
    def __init__(self, tree, lm, scale):
        self.lm, self.scale = lm, scale
        self.pause = tree.pause_nodes
        self.group = [-1]*len(tree.arcs)
        self.branches = []
        self.words = []
        self.priors = []
        self.unigram = []
        positions = defaultdict(list)

        def visit(j):
            start = len(self.words)
            labels = tree.ends.get(j, ())
            for word in labels:
                positions[word].append(len(self.words))
                self.words.append(word)
                weight = tree.weights.get((j,word),0.)
                self.priors.append(weight)
                self.unigram.append(scale*lm.logprob(word, ()) + weight)
            children = [visit(child) for child, _, _ in tree.arcs[j] if child != j]
            if not labels and len(children) == 1:
                group = children[0]
            else:
                group = len(self.branches)
                stop = len(self.words)
                order = sorted(range(start, stop), key=self.unigram.__getitem__, reverse=True)
                self.branches.append((start, stop, order))
            self.group[j] = group
            return group

        visit(0)
        self.overrides = None
        if isinstance(lm, ArpaLM):
            index = defaultdict(list)
            for probs in lm.probs[2:]:
                for key in probs:
                    if key[-1] in positions:
                        index[key[:-1]].extend(positions[key[-1]])
            for ids in index.values():
                ids.sort()
            self.overrides = dict(index)
        self.best = lru_cache(131072)(self._best)
        self.pause_best = lru_cache(4096)(self._pause_best)

    def _best(self, group, h):
        lo, hi, order = self.branches[group]
        if not order:
            return -float("inf")
        if self.overrides is None or len(order) == 1:
            return max(self.scale*self.lm.logprob(self.words[i], h)+self.priors[i] for i in order)
        while len(h) > 1 and h[0] == h[1] == BOS:
            h = h[1:]
        if not h:
            return self.unigram[order[0]]
        ids = self.overrides.get(h, ())
        i = bisect_left(ids, lo)
        if i == len(ids) or ids[i] >= hi:
            return self.scale*self.lm.bows[len(h)].get(h, 0.) + self.best(group, h[1:])
        shadowed = set()
        value = -float("inf")
        bow = 0.
        while h:
            ids = self.overrides.get(h, ())
            probs = self.lm.probs[len(h)+1]
            for i in ids[bisect_left(ids, lo):bisect_left(ids, hi)]:
                if i not in shadowed:
                    value = max(value, self.scale*(bow+probs[h+(self.words[i],)])+self.priors[i])
                    shadowed.add(i)
            bow += self.lm.bows[len(h)].get(h, 0.)
            h = h[1:]
        for i in order:
            if i not in shadowed:
                return max(value, self.scale*bow+self.unigram[i])
        return value

    def _pause_best(self, h):
        return self.best(self.group[0], h), self.scale*self.lm.logprob(EOS, h)

    def __call__(self, j, h, penalty, after_word):
        if j in self.pause:
            word, eos = self.pause_best(h)
            return max(word+penalty, eos) if after_word else word+penalty
        return self.best(self.group[j], h)+penalty
