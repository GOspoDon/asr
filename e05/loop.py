"""Viterbi over mono or observed within-word triphones; no word vocabulary."""
import math
import numpy as np
from ruasr.audio.io import load_audio
from ruasr.data.kaldi import read_kv, load_data_dir
from ruasr.features.frontend import FeatureExtractor
from ruasr.storage.acoustic_io import load_acoustic
from .common import phones, dump, errors, summary, MODELS


def prior(names, train=None):
    # Last row is BOS. Silence is scored like a phone, omitted from PER.
    ids = {p: i for i, p in enumerate(names)}
    counts = np.ones((len(names)+1, len(names)))
    if train:
        for text in read_kv(train).values():
            prev = -1
            for symbol in phones(text):
                cur = ids[symbol]
                counts[prev, cur] += 1
                prev = cur
    return np.log(counts/counts.sum(axis=1, keepdims=True))


class PhoneLoop:
    def __init__(self, acoustic, lm, penalty):
        self.am, self.lm, self.penalty = acoustic, lm, penalty
        self.ctx = acoustic.contexts
        left, center, right = self.ctx.T
        self.left, self.center, self.right = left, center, right
        self.pdf = acoustic.bank.pdf_ids
        with np.errstate(divide="ignore"):
            a = np.log(acoustic.bank.transitions[acoustic.bank.transition_ids].astype(float))
        self.entry = a[:, 0, 1]
        self.loop = a[:, [1, 2, 3], [1, 2, 3]]
        self.fwd = a[:, [1, 2, 3], [2, 3, 4]]
        # Exits sharing (center,right) have identical futures. For an
        # internal destination require both sides of the overlap.
        n = len(acoustic.phones)
        keys = center*(n+1)+right+1
        self.order = keys.argsort()
        groups, self.starts = np.unique(keys[self.order], return_index=True)
        self.lengths = np.diff(np.r_[self.starts, len(keys)])
        lookup = np.full(n*(n+1), -1)
        lookup[groups] = np.arange(len(groups))
        self.inside = np.flatnonzero(left >= 0)
        self.src = lookup[left[self.inside]*(n+1)+center[self.inside]+1]
        if (self.src < 0).any():
            raise ValueError("orphan internal context")
        self.bound = np.flatnonzero(left == -1)
        self.endgroups = np.flatnonzero(groups % (n+1) == 0)
        self.ends = groups[self.endgroups]//(n+1)

    def decode(self, e):
        n = len(self.ctx)
        if len(e) < 3:
            raise ValueError("fewer than three frames")
        score = np.full((n, 3), -np.inf)
        score[self.bound, 0] = (self.lm[-1, self.center[self.bound]] + self.entry[self.bound]
                                + e[0, self.pdf[self.bound, 0]])
        # Trace only changes of state. Back pointers distinguish repeats.
        first = np.full((len(e), n), -1, np.int32)
        move = np.zeros((len(e), n, 2), bool)
        inside, bound, c = self.inside, self.bound, self.center
        for t in range(1, len(e)):
            forward = score + self.fwd
            stay = score + self.loop
            values = forward[self.order, 2]
            maxima = np.maximum.reduceat(values, self.starts)
            chosen = self.order[np.minimum.reduceat(np.where(
                values == np.repeat(maxima, self.lengths), np.arange(n), n), self.starts)]
            # At a word edge the previous right and next left must both be #.
            edge = maxima[self.endgroups, None] + self.lm[self.ends]
            pred = np.empty(n, int)
            pred[bound] = chosen[self.endgroups[edge.argmax(axis=0)[c[bound]]]]
            pred[inside] = chosen[self.src]
            cross = forward[pred, 2]+self.entry+self.penalty+self.lm[c[pred], c]
            first[t] = np.where(cross > stay[:, 0], pred, -1)
            move[t] = forward[:, :2] > stay[:, 1:]
            stay[:, 0] = np.maximum(cross, stay[:, 0])
            stay[:, 1:] = np.maximum(forward[:, :2], stay[:, 1:])
            score = stay + e[t, self.pdf]
        final = np.where(self.right == -1, score[:, 2]+self.fwd[:, 2], -np.inf)
        node = final.argmax()
        best = float(final[node])
        if not math.isfinite(best):
            raise ValueError("no complete path")
        state, end, acoustic, trans = 2, len(e), 0., self.fwd[node, 2]
        spans = []
        for t in reversed(range(len(e))):
            acoustic += e[t, self.pdf[node, state]]
            if state == 0 and (t == 0 or first[t, node] >= 0):
                prev = first[t, node]
                prior_score = self.lm[c[prev] if t else -1, c[node]]
                names = self.am.phones
                spans.append(dict(phone=names[c[node]], context=[names[p] if p >= 0 else "#"
                             for p in self.ctx[node]], begin=t*.01, end=end*.01, duration=(end-t)*.01,
                             acoustic=acoustic, transition=trans+self.entry[node], lm=prior_score,
                             penalty=self.penalty if t else 0.))
                node, state, end = prev, 2, t
                acoustic, trans = 0., self.fwd[node, 2]
            elif state and move[t, node, state-1]:
                state -= 1
                trans += self.fwd[node, state]
            else:
                trans += self.loop[node, state]
        spans.reverse()
        parts = {k: sum(p[k] for p in spans) for k in ("acoustic", "transition", "lm", "penalty")}
        if not math.isclose(sum(parts.values()), best, abs_tol=1e-6):
            raise ArithmeticError("phone traceback")
        return dict(segments=spans, score=best, components=parts,
                    hypothesis=[s["phone"] for s in spans if s["phone"] != "sil"])


def run(args):
    am, cfg, cmn, _ = load_acoustic(MODELS[args.model])
    decoder = PhoneLoop(am, prior(am.phones, args.bigram), args.penalty)
    fe = FeatureExtractor(cfg, cmn)
    scorer = am.scorer()

    def one(path):
        x = fe.extract(load_audio(path, cfg.sample_rate))
        return decoder.decode(scorer.log_likelihoods(x).astype(float))

    if args.wav:
        return dump(one(args.wav), args.out)
    manual = read_kv(args.manual) if args.manual else {}
    rows = []
    for u in load_data_dir(args.data, need_text=True)[:args.limit]:
        ref = manual[u.id].split() if u.id in manual else phones(u.text)
        if not ref or set(ref)-set(am.phones):
            raise ValueError(u.id)
        ref = [p for p in ref if p != "sil"]
        result = one(u.wav)
        rows.append(dict(id=u.id, text=u.text, reference=ref, source="manual" if u.id in manual else "G2P",
                         **result, **errors(ref, result["hypothesis"])))
    stats = summary(rows)
    dump(dict(model=args.model, penalty=args.penalty, bigram=args.bigram, records=rows, **stats), args.out)
    if args.out:
        print({k: v for k, v in stats.items() if k != "confusion"})
