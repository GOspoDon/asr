import math
from itertools import product
from types import SimpleNamespace
import unittest

import numpy as np
from ruasr.acoustic.hmm import HMMBank
from ruasr.config import DecoderConfig
from ruasr.decoding.lookahead import Preview
from ruasr.decoding.token_passing import LexiconTree, StreamingDecoder
from ruasr.language.arpa import ArpaLM, BOS, EOS


class PreviewTests(unittest.TestCase):
    def setUp(self):
        lex = SimpleNamespace(prons={"a": ["x"], "ab": ["xy"], "b": ["y"], "c": ["x"]})
        self.tree = LexiconTree(lex, dict(x=1, y=2), 0, HMMBank.monophone(np.full(9, .4)))
        self.lm = ArpaLM(3, [{}, {("a",): -.1, ("ab",): -1, ("b",): -2,
                                   ("c",): -3, (EOS,): -1},
                             {(BOS,"a"): -5, ("a","ab"): -.5, ("b","a"): -.3},
                             {("a","b","a"): -5, ("a","b","c"): -.8}],
                         [{}, {(BOS,): -.4, ("a",): -.6}, {("a","b"): -.7}, {}])

    def test_exact_backoff_including_shadowed_best(self):
        def reachable(j):
            yield from self.tree.ends.get(j, ())
            for child, _, _ in self.tree.arcs[j]:
                if child != j:
                    yield from reachable(child)
        for scale in (2., -1.):
            preview = Preview(self.tree, self.lm, scale)
            for history in [(BOS,BOS), ("a","b"), ("z","a"), ("a","unknown")]:
                for j in range(len(self.tree.pdf)):
                    pause = j in self.tree.pause_nodes
                    scores = [scale*self.lm.logprob(w, history)-3 for w in reachable(0 if pause else j)]
                    if pause:
                        scores.append(scale*self.lm.logprob(EOS, history))
                    self.assertAlmostEqual(preview(j, history, -3, True), max(scores))

    def test_no_pruning(self):
        e = np.random.default_rng(42).normal(size=(16,9))
        expected = None
        for ahead, merge in product([False, True], repeat=2):
            # A large finite beam exercises actual ranking with no token removed.
            cfg = DecoderConfig(beam=1e9, max_active=0, max_histories=0, max_word_ends=0,
                                word_penalty=-1.25, lm_scale=2.)
            d = StreamingDecoder(self.tree, self.lm, cfg, lookahead=ahead, recombine_first=merge)
            d.advance(e)
            hyp = d.finalize()
            self.assertTrue(math.isfinite(hyp.score))
            if expected is None:
                expected = hyp
            self.assertEqual(hyp, expected)

    def test_cap_counts_unique_histories(self):
        tree = LexiconTree(SimpleNamespace(prons=dict(a=["x"], b=["x"], c=["y"], d=["y"])),
                           dict(x=1, y=2), 0, HMMBank.monophone(np.full(9, .4)))
        def logprob(word, h):
            if word == EOS:
                return 0 if h == ("d",) else -20
            return {"a": -.5, "b": -.7, "c": -.2, "d": -2}[word]
        lm = SimpleNamespace(order=2, logprob=logprob)
        e = np.full((6, 9), -np.inf)
        e[np.arange(6), np.arange(3, 9)] = 0.
        for ahead, merge in product([False, True], repeat=2):
            cfg = DecoderConfig(beam=1000, max_active=0, max_histories=0, sil_prob=0,
                                max_word_ends=2, lm_scale=1.)
            d = StreamingDecoder(tree, lm, cfg, lookahead=ahead, recombine_first=merge)
            d.advance(e)
            self.assertEqual(d.finalize().text, "a d" if merge else "a c")
