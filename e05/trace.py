"""Attach backpointers to production arc costs without changing comparisons."""
from copy import copy
from itertools import groupby
import numpy as np
from .lexical import detail, contexts, pdf
from ruasr.decoding.token_passing import StreamingDecoder


class Edge:
    __slots__ = ("node", "cost")

    def __init__(self, node, cost):
        self.node, self.cost = node, cost

    def __radd__(self, value):
        return Score(float(value)+self.cost, (self.node, getattr(value, "tail", None)))


class Score(float):
    def __new__(cls, value, tail):
        x = float.__new__(cls, value)
        x.tail = tail
        return x

    def __add__(self, other):
        if isinstance(other, Edge):
            return other.__radd__(self)
        return Score(float(self)+other, self.tail)


class Arcs:
    def __init__(self, arcs):
        self.arcs = arcs
        self.cache = {}

    def __getitem__(self, i):
        if i not in self.cache:
            self.cache[i] = [(j, pid, Edge(j, cost)) for j, pid, cost in self.arcs[i]]
        return self.cache[i]

    def __len__(self):
        return len(self.arcs)


def trace(m, cfg, e, expected):
    tree = copy(m.tree)
    tree.arcs = Arcs(tree.arcs)
    j, cost = tree.pause
    tree.pause = j, Edge(j, cost)
    dec = StreamingDecoder(tree, m.lm, cfg)
    dec.advance(e)
    hyp = dec.finalize()
    if hyp != expected:
        raise ArithmeticError("instrumentation changed search")
    nodes = []
    tail = hyp.score.tail
    while tail:
        node, tail = tail
        nodes.append(node)
    nodes.reverse()
    if len(nodes) != len(e):
        raise ArithmeticError("missing frame")
    ids = np.array([tree.pdf[node] for node in nodes])
    frames, variants, wi, t = [], [], 0, 0
    runs = [(node, len(list(group))) for node, group in groupby(nodes)]
    i = 0
    while i < len(runs):
        if runs[i][0] in tree.pause_nodes:
            symbols, label = ["sil"], -1
        else:
            label = wi
            word, end = hyp.words[wi], hyp.end_frames[wi]
            j = i
            stop = t
            while stop < end:
                stop += runs[j][1]
                j += 1
            actual = [tree.pdf[node] for node, _ in runs[i:j]]
            for v, symbols in enumerate(m.lexicon.prons[word]):
                if actual == [p for ctx in contexts(m, symbols) for p in pdf(m, ctx)]:
                    variants.append(v)
                    break
            else:
                raise ArithmeticError("variant missing")
            wi += 1
        for symbol in symbols:
            for state in range(3):
                n = runs[i][1]
                frames.extend([(symbol, label, state)]*n)
                i += 1
                t += n
    return detail(m, cfg, e, hyp.words, variants, frames, ids, float(hyp.score))


def word_nodes(tree, m, item, parents):
    pron = m.lexicon.prons[item["word"]][item["variant"]-1]
    ids = [p for ctx in contexts(m, pron) for p in pdf(m, ctx)]
    for node, labels in tree.ends.items():
        if item["word"] not in labels:
            continue
        path = []
        while node:
            path.append(node)
            node = parents[node]
        path.reverse()
        if [tree.pdf[j] for j in path] == ids:
            return path
    raise ValueError(item)


def first_loss(m, cfg, e, path):
    """Follow a fixed Viterbi alignment up to its first missing search key."""
    tree = m.tree
    parents = {j: i for i, arcs in enumerate(tree.arcs) for j, _, _ in arcs if j != i}
    chains = [word_nodes(tree, m, w, parents) for w in path["words"]]
    dec = StreamingDecoder(tree, m.lm, cfg)
    hist = dec.initial
    pos = 0
    score = 0.
    prev = 0
    optional = True
    for span in path["segments"]:
        wi = span["word_index"]
        start, stop = round(span["begin"]*100), round(span["end"]*100)
        chain = tree.pause_nodes if wi < 0 else chains[wi]
        for t in range(start, stop):
            state = path["states"][t]
            node = chain[pos+state]
            if not prev and optional:
                score += dec.take if wi < 0 else dec.skip
            if not prev and wi < 0:
                cost = tree.pause[1]
            else:
                cost = next(cost for j, _, cost in tree.arcs[prev] if j == node)
            score += cost + float(e[t, tree.pdf[node]])
            dec._frame(e[t].tolist())
            retained = next((s for s, h, bp, j in dec.active if j == node and h == hist), None)
            if retained is None:
                gap = dec.active[0][0]-score if dec.active else None
                reason = "beam" if gap is not None and gap > cfg.beam else "max_active"
                return dict(frame=t, node=node, word_index=wi, reason=reason,
                            active=len(dec.active), below_best=gap)
            if abs(retained-score) > 1e-6:
                return dict(frame=t, word_index=wi, reason="state_recombination",
                            alternative_gain=retained-score)
            prev = node
        pos += 3
        if pos < len(chain):
            continue
        score += tree.forward[node]
        optional = wi >= 0
        if optional:
            word = path["words"][wi]["word"]
            score += cfg.word_penalty + dec._lm(word, hist) + tree.weights.get((node,word),0.)
            hist = hist[1:]+(word,) if hist else ()
            if not any(h == hist and opt and abs(s-score) < 1e-6 for s, h, bp, opt in dec.starts):
                # Reconstruct word-end order before history recombination.
                ends = [(s+tree.forward[j]+cfg.word_penalty+dec._lm(w, h)+tree.weights.get((j,w),0.),
                         h[1:]+(w,) if h else (), j, w)
                        for s, h, _, j in dec.active for w in tree.ends.get(j, ())]
                ends.sort(key=lambda x: -x[0])
                rank = next(i for i, (s, h, j, w) in enumerate(ends)
                            if h == hist and j == node and w == word and abs(s-score) < 1e-6)
                earlier = {h for _, h, _, _ in ends[:rank]}
                if cfg.max_word_ends and rank >= cfg.max_word_ends:
                    reason = "max_word_ends"
                elif hist in earlier:
                    reason = "history_recombination"
                elif score < ends[0][0]-cfg.beam:
                    reason = "word_beam"
                else:
                    reason = "max_histories"
                return dict(frame=stop-1, word_index=wi, reason=reason,
                            rank=rank+1, previous_histories=len(earlier))
        pos = prev = 0
    return dict(reason="retained", score=score+(dec.skip if optional else 0)+dec._lm("</s>", hist))
