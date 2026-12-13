"""Sparse streaming Viterbi over a tied emitting-state trie."""
import math
from functools import lru_cache
from time import perf_counter
from dataclasses import dataclass, field
from typing import List

import numpy as np

from ruasr.language.arpa import BOS, EOS
from ruasr.phonetics.context import expand_word

NEG = -math.inf


@dataclass
class Hypothesis:
    words: List[str] = field(default_factory=list)
    end_frames: List[int] = field(default_factory=list)   # кадр окончания каждого слова
    score: float = float("-inf")

    @property
    def text(self) -> str:
        return " ".join(self.words)


class LexiconTree:
    """Share equal state prefixes only under the same parent and transition matrix."""

    def __init__(self, lexicon, phone_to_id, sil_id, bank, tree=None):
        with np.errstate(divide='ignore'):
            loga = np.log(bank.transitions.astype(float)).tolist()
        children, pdf, forward, ends = [[]], [None], [0.], {}
        trie = {}

        def append(parent, ctx):
            center = ctx[1]
            # load_tied validates central-phone transition tying for all rows.
            tid = center if tree else int(bank.transition_ids[center])
            ids = tree.lookup(ctx) if tree else bank.pdf_ids[center]
            a = loga[tid]
            for i, pid in enumerate(ids, 1):
                key = parent, tid, i, int(pid)
                if key not in trie:
                    dest = len(pdf)
                    trie[key] = dest
                    children.append([])
                    pdf.append(int(pid))
                    forward.append(a[i][i+1])
                    children[dest].append((dest, a[i][i]))
                    entry = a[0][1] if i == 1 else 0.
                    children[parent].append((dest, forward[parent]+entry))
                parent = trie[key]
            return parent

        self.sil_end = append(0, (-1, sil_id, -1))
        self.pause_nodes = range(1, self.sil_end + 1)
        self.pause = children[0].pop()
        trie.clear()  # Optional silence cannot share its exit with a lexical phone.
        self.weights = {}
        for word, variants in sorted(lexicon.prons.items()):
            for v,pron in enumerate(variants):
                parent = 0
                for ctx in expand_word([phone_to_id[p] for p in pron], sil_id):
                    parent = append(parent, ctx)
                labels = ends.setdefault(parent, [])
                if word in getattr(lexicon,"weights",{}):
                    self.weights[parent,word] = max(self.weights.get((parent,word),NEG),
                                                    lexicon.log_weight(word,v))
                if word not in labels:
                    labels.append(word)
        self.arcs = [[(j, pdf[j], cost) for j, cost in row if cost != NEG]
                     for row in children]
        self.ends, self.forward, self.pdf = ends, forward, pdf


@dataclass(eq=False)
class Trace:
    word: str
    frame: int
    prev: object


class StreamingDecoder:
    """A frame stores (score, history, trace, emitting node). No global trace arena."""

    def __init__(self, tree, lm, cfg, *, lookahead=None, recombine_first=None):
        if lookahead is None:
            lookahead = getattr(cfg, "lookahead", False)
        if recombine_first is None:
            recombine_first = getattr(cfg, "recombine_first", False)
        if not (0 <= cfg.sil_prob <= 1 and cfg.beam > 0 and
                math.isfinite(cfg.lm_scale) and math.isfinite(cfg.word_penalty) and
                all(type(k) is int and k >= 0 for k in
                    (cfg.max_active, cfg.max_histories, cfg.max_word_ends))):
            raise ValueError("invalid search limits")
        self.tree, self.cfg = tree, cfg
        self.recombine_first = recombine_first
        self.preview = None
        if lookahead and (cfg.lm_scale or cfg.word_penalty or tree.weights):
            from .lookahead import get_preview
            self.preview = get_preview(tree, lm, cfg.lm_scale)
        self.lp = lru_cache(32768)(lm.logprob)
        self.initial = (BOS,) * (lm.order-1)
        p = cfg.sil_prob
        self.skip = math.log1p(-p) if p < 1 else NEG
        self.take = math.log(p) if p else NEG
        self.reset()

    def reset(self):
        self.active = []
        self.starts = [(0., self.initial, None, True)]
        self.stats = dict(frames=0, active=0, peak_active=0, completed=0, dropped=0,
                          merged=0, expansion_s=0., recombination_s=0., pruning_s=0.,
                          lm_s=0., trace_s=0., nodes=len(self.tree.pdf)-1)

    def advance(self, emissions):
        for e in emissions:
            self._frame(e.tolist())

    def _frame(self, e):
        t = perf_counter()
        tree, cfg, stats = self.tree, self.cfg, self.stats
        arcs = tree.arcs
        candidates = []
        for s, h, bp, node in self.active:
            for j, pdf, cost in arcs[node]:
                candidates.append((s+cost+e[pdf], h, bp, j))
        for s, h, bp, optional in self.starts:
            if optional and self.take != NEG:
                j, cost = tree.pause
                candidates.append((s+self.take+cost+e[tree.pdf[j]], h, bp, j))
            base = s+self.skip if optional else s
            if base != NEG:
                for j, pdf, cost in arcs[0]:
                    candidates.append((base+cost+e[pdf], h, bp, j))
        t1 = perf_counter()
        stats['expansion_s'] += t1-t
        winners = {}
        for token in candidates:
            s, h, bp, j = token
            # For a unigram both pauses have history (). Only a pause after
            # a word may accept EOS, so keep the initial one separate.
            key = j, (None if not h and bp is None and j in tree.pause_nodes else h)
            old = winners.get(key)
            if s > (old[0] if old else NEG):
                winners[key] = token
        stats['merged'] += len(candidates)-len(winners)
        t2 = perf_counter()
        stats['recombination_s'] += t2-t1
        # Stable insertion order breaks ties, including at the active-token cap.
        if self.preview is None or (not cfg.max_active and math.isinf(cfg.beam)):
            ranked = sorted(winners.values(), key=score, reverse=True)
            cutoff = ranked[0][0]-cfg.beam if ranked else NEG
            if cfg.max_active:
                ranked = ranked[:cfg.max_active]
            self.active = [tok for tok in ranked if tok[0] >= cutoff]
        else:
            # Only the pruning key changes. The path retains its original score.
            preview = self.preview
            groups, best, penalty = preview.group, preview.best, cfg.word_penalty
            scored = []
            for tok in winners.values():
                s, h, bp, j = tok
                group = groups[j]
                bonus = (best(group, h) + penalty if group >= 0
                         else preview(j, h, penalty, bp is not None))
                scored.append((s + bonus, tok))
            scored.sort(key=score, reverse=True)
            cutoff = scored[0][0]-cfg.beam if scored else NEG
            self.active = [tok for value,tok in scored[:cfg.max_active or None] if value >= cutoff]
        stats['dropped'] += len(winners)-len(self.active)
        stats['frames'] += 1
        stats['active'] += len(self.active)
        stats['peak_active'] = max(stats['peak_active'], len(self.active))
        t3 = perf_counter()
        stats['pruning_s'] += t3-t2

        # A silence exit must bypass the optional branch on the next frame.
        starts, words = [], []
        for s, h, bp, j in self.active:
            if j == tree.sil_end and tree.forward[j] != NEG:
                starts.append((s+tree.forward[j], h, bp, False))
            elif j in tree.ends:
                for w in tree.ends[j]:
                    value = s+tree.forward[j]+cfg.word_penalty+self._lm(w, h)
                    if tree.weights:
                        value += tree.weights.get((j,w),0.)
                    if value > NEG:
                        words.append((value, h[1:]+(w,) if h else (), bp, w))
        stats['completed'] += len(words)
        words.sort(key=score, reverse=True)
        if cfg.max_word_ends and not self.recombine_first:
            stats['dropped'] += max(0, len(words)-cfg.max_word_ends)
            words = words[:cfg.max_word_ends]
        seen = set()
        for s, h, bp, w in words:
            if h in seen:
                stats['merged'] += 1
            elif (s < words[0][0]-cfg.beam or (cfg.max_histories and len(seen) >= cfg.max_histories)
                  or (self.recombine_first and cfg.max_word_ends and len(seen) >= cfg.max_word_ends)):
                stats['dropped'] += 1
            else:
                seen.add(h)
                starts.append((s, h, Trace(w, stats['frames'], bp), True))
        self.starts = starts
        stats['lm_s'] += perf_counter()-t3

    def _lm(self, word, history):
        return self.cfg.lm_scale*self.lp(word, history) if self.cfg.lm_scale else 0.

    def _trace(self, value, bp):
        t = perf_counter()
        hyp = Hypothesis(score=value)
        while bp:
            hyp.words.append(bp.word)
            hyp.end_frames.append(bp.frame)
            bp = bp.prev
        hyp.words.reverse()
        hyp.end_frames.reverse()
        self.stats['trace_s'] += perf_counter()-t
        return hyp

    def partial(self):
        if not self.active:
            return Hypothesis()
        s, _, bp, _ = self.active[0]
        return self._trace(s, bp)

    def finalize(self):
        best, tail = NEG, None
        for s, h, bp, optional in self.starts:
            if bp:
                value = s+(self.skip if optional else 0.)+self._lm(EOS, h)
                if value > best:
                    best, tail = value, bp
        return self._trace(best, tail)


def score(token):
    return token[0]
