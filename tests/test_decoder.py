import math
import unittest
import weakref
from types import SimpleNamespace

import numpy as np

from ruasr.config import DecoderConfig
from ruasr.decoding.token_passing import LexiconTree, StreamingDecoder
from ruasr.language.arpa import BOS, EOS


class LM:
    order = 3

    def logprob(self, w, h):
        return {((BOS, BOS), 'a'): -1, ((BOS, BOS), 'b'): -2,
                ((BOS, 'b'), 'c'): 0, (('b', 'c'), EOS): -.5}.get((h, w), -10)


def graph(prons, tree=None):
    # Deliberately sub-stochastic weights to detect implicit complements.
    a = np.zeros((3, 5, 5))
    a[:, 0, 1] = .8
    for i in range(1, 4):
        a[:, i, i] = .3
        a[:, i, i+1] = .6
    a[1, 3, 4] = .4
    bank = SimpleNamespace(transitions=a, transition_ids=np.arange(3),
                           pdf_ids=np.arange(9).reshape(3, 3))
    return LexiconTree(SimpleNamespace(prons=prons), dict(x=0, y=1, sil=2), 2, bank, tree)


def decoder(trie, **kw):
    opts = dict(beam=math.inf, max_active=0, max_histories=0, max_word_ends=0,
                sil_prob=0, lm_scale=1)
    return StreamingDecoder(trie, LM(), DecoderConfig(**(opts | kw)))


class Search(unittest.TestCase):
    def test_histories(self):
        trie = graph(dict(a=['x'], b=['x'], c=['y']))
        e = np.full((6, 9), -np.inf)
        np.fill_diagonal(e, 0)
        for opts, expected in [({}, 'b c'), (dict(max_histories=1), 'a c'),
                               (dict(beam=.1), 'a c')]:
            d = decoder(trie, **opts)
            d.advance(e[:2])
            self.assertEqual(d.finalize().score, -math.inf)
            d.advance(e[2:])
            h = d.finalize()
            self.assertEqual(h.text, expected)
            self.assertEqual(h.end_frames, [3, 6])
            if not opts:
                self.assertAlmostEqual(h.score, math.log(.8**2 * .6**5 * .4) - 2.5)
            d.advance(np.full((4, 9), -np.inf))
            self.assertEqual(d.finalize().score, -math.inf)

    def test_enumerate(self):
        words = dict(a=['x', 'y'], b=['x'], c=['xy'])
        e = np.random.default_rng(42).normal(size=(13, 9))
        d = decoder(graph(words), sil_prob=.35, word_penalty=.75)
        # Enumerate phone sequences, silence choices and all state durations.
        for n in range(1, 14):
            paths = [(-math.inf, (), ())]
            def phone(t, score, p, done, i=0):
                if t >= n:
                    return
                s = score + e[t, 3*p+i] + (math.log(.8) if i == 0 else 0)
                phone(t+1, s+math.log(.3)- (math.log(.8) if i == 0 else 0), p, done, i)
                if i < 2:
                    phone(t+1, s+math.log(.6), p, done, i+1)
                else:
                    done(t+1, s+math.log(.4 if p == 1 else .6))

            def boundary(t, s, ws, ends):
                h = ((BOS, BOS)+ws)[-2:]
                def start(k, v):
                    if k == n and ws:
                        paths.append((v+LM().logprob(EOS, h), ws, ends))
                    if k+3 > n:
                        return
                    for w, variants in words.items():
                        def pronounce(j, z, rest):
                            if rest:
                                phone(j, z, 'xy'.index(rest[0]), lambda l, r: pronounce(l, r, rest[1:]))
                            else:
                                boundary(j, z+.75+LM().logprob(w, h), ws+(w,), ends+(j,))
                        for pron in variants:
                            pronounce(k, v, pron)
                start(t, s+math.log(.65))
                phone(t, s+math.log(.35), 2, start)
            boundary(0, 0, (), ())
            d.advance(e[n-1:n])
            best, ws, ends = max(paths)
            hyp = d.finalize()
            self.assertAlmostEqual(hyp.score, best)
            self.assertEqual((hyp.words, hyp.end_frames), (list(ws), list(ends)))

    def test_context(self):
        seen = set()
        def lookup(ctx):
            seen.add(ctx)
            return [6, 7, 8] if ctx[1] == 2 else [3, 4, 5]
        d = decoder(graph(dict(a=['xy']), SimpleNamespace(lookup=lookup)))
        self.assertEqual(seen, {(-1, 0, 1), (0, 1, -1), (-1, 2, -1)})
        e = np.full((6, 9), -np.inf)
        np.fill_diagonal(e[:, 3:6], 0)
        np.fill_diagonal(e[3:, 3:6], 0)
        d.advance(e)
        self.assertEqual(d.finalize().text, 'a')

    def test_mandatory_pause_and_ties(self):
        trie = graph(dict(b=['x'], a=['x']))
        d = decoder(trie, sil_prob=1, lm_scale=0)
        e = np.full((9, 9), -np.inf)
        for t, pid in enumerate([6, 7, 8, 0, 1, 2, 6, 7, 8]):
            e[t, pid] = 0
        d.advance(e[:8])
        self.assertEqual(d.partial().text, 'a')
        self.assertEqual(d.finalize().score, -math.inf)
        d.advance(e[8:])
        self.assertEqual(d.finalize().end_frames, [6])
        self.assertAlmostEqual(d.finalize().score, 3*math.log(.8*.6**3))

    def test_order_and_cap(self):
        trie = graph(dict(a=['x'], c=['y']))
        for order in (1, 4):
            lm = LM()
            lm.order = order
            d = StreamingDecoder(trie, lm, DecoderConfig(max_active=1, sil_prob=0))
            e = np.full((6, 9), -np.inf)
            np.fill_diagonal(e, 0)
            d.advance(e)
            self.assertEqual(d.starts[0][1], () if order == 1 else (BOS, 'a', 'c'))
            self.assertEqual(d.stats['peak_active'], 1)

    def test_unigram_initial_pause_cannot_hide_final_pause(self):
        lm = LM()
        lm.order = 1
        d = StreamingDecoder(graph(dict(a=['x'])), lm, DecoderConfig(
            beam=math.inf, sil_prob=.5, max_active=0, max_word_ends=0, max_histories=0))
        # The all-silence path scores higher, but cannot terminate.
        e = np.zeros((6, 9))
        e[3:, :6] = -np.inf
        d.advance(e)
        self.assertEqual(d.finalize().text, 'a')

    def test_release(self):
        d = decoder(graph(dict(a=['x'], b=['x'])))
        e = np.full((3, 9), -np.inf)
        np.fill_diagonal(e, 0)
        d.advance(e)
        lost = weakref.ref(d.starts[-1][2])
        d.advance(np.tile(e, (1000, 1)))
        self.assertIsNone(lost())
        self.assertEqual(len(d.finalize().words), 1001)
