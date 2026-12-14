import math
import unittest
from itertools import product, combinations
from types import SimpleNamespace
import numpy as np
from ruasr.acoustic.hmm import HMMBank
from ruasr.config import DecoderConfig
from ruasr.decoding.token_passing import LexiconTree
from ruasr.phonetics.g2p import Lexicon
from .common import errors
from .loop import PhoneLoop
from .lexical import constrained, recognize
from .trace import first_loss, trace


def exhaustive(am, emissions, prior, penalty):
    """Independently enumerate context strings and positive state durations."""
    n = len(emissions)
    scores = []
    for length in range(1, n//3+1):
        for seq in product(range(len(am.contexts)), repeat=length):
            triples = am.contexts[list(seq)]
            if triples[0, 0] != -1 or triples[-1, 2] != -1:
                continue
            if any(not ((r == -1 and l == -1) or (r == b and l == a))
                   for (_, a, r), (l, b, _) in zip(triples, triples[1:])):
                continue
            for cuts in combinations(range(1, n), 3*length-1):
                bounds = (0, *cuts, n)
                score = penalty*(length-1)
                prev = -1
                for i, hmm in enumerate(seq):
                    phone = triples[i, 1]
                    score += prior[prev, phone]
                    prev = phone
                    trans = am.bank.transitions[am.bank.transition_ids[hmm]]
                    score += math.log(trans[0, 1])
                    for j, pdf in enumerate(am.bank.pdf_ids[hmm]):
                        a, b = bounds[3*i+j:3*i+j+2]
                        score += sum(emissions[a:b, pdf])
                        score += (b-a-1)*math.log(trans[j+1, j+1])+math.log(trans[j+1, j+2])
                scores.append(score)
    return max(scores)


class Diagnostics(unittest.TestCase):
    def test_loops(self):
        rng = np.random.default_rng(42)
        for tri in (False, True):
            ctx = [(-1, 0, -1), (-1, 1, -1)]
            if tri:
                ctx += [(-1, 0, 1), (0, 1, -1), (1, 0, -1)]
                ctx += [(-1, 1, 0)]
            bank = HMMBank.monophone(rng.uniform(.1, .9, 6))
            bank.pdf_ids = np.arange(3*len(ctx)).reshape(-1, 3)
            bank.transition_ids = np.array(ctx)[:, 1]
            am = SimpleNamespace(phones=["a", "b"], bank=bank, contexts=np.array(ctx))
            lm = np.log([[.6, .4], [.2, .8], [.5, .5]])
            decoder = PhoneLoop(am, lm, -.2)
            for n in (3, 5, 6, 8, 10):
                e = rng.normal(size=(n, 3*len(ctx)))
                if tri and n == 6:
                    e[np.arange(6), np.arange(6, 12)] += 40
                result = decoder.decode(e)
                self.assertAlmostEqual(result["score"], exhaustive(am, e, lm, -.2))
                self.assertAlmostEqual(result["segments"][-1]["end"], n*.01)
                if tri and n == 6:
                    self.assertEqual(result["hypothesis"], ["a", "b"])

    def test_components_and_search(self):
        bank = HMMBank.monophone(np.full(9, .4))
        ids = {"sil": 0, "a": 1, "b": 2}
        am = SimpleNamespace(phones=list(ids), phone_to_id=ids, sil_id=0, bank=bank)
        lex = Lexicon()
        lex.add("x", ["a"])
        lex.add("x", ["b"])
        lex.add("y", ["a", "b"])
        lm = SimpleNamespace(order=2, logprob=lambda w, h: -.2 if w == "x" else -.3)
        m = SimpleNamespace(lexicon=lex, acoustic=am, context_tree=None, lm=lm,
                            tree=LexiconTree(lex, ids, 0, bank))
        cfg = DecoderConfig(beam=math.inf, max_histories=0, max_word_ends=0, max_active=0,
                            sil_prob=.35, lm_scale=2, word_penalty=-.75)
        e = np.random.default_rng(3).normal(size=(12, 9))
        # Force a pause and the second pronunciation.
        e[np.arange(6), [0, 1, 2, 6, 7, 8]] += 100
        h, _ = recognize(m, cfg, e)
        options = [constrained(m, cfg, e, words) for n in range(1, 5)
                   for words in product(["x", "y"], repeat=n)]
        self.assertAlmostEqual(h.score, max(r["score"] for r in options if r["reachable"]))
        actual = trace(m, cfg, e, h)
        self.assertAlmostEqual(h.score, sum(actual["components"].values()))
        self.assertEqual(actual["words"][0]["variant"], 2)
        r = constrained(m, cfg, e, h.words)
        self.assertEqual(first_loss(m, cfg, e, r)["reason"], "retained")
        self.assertFalse(constrained(m, cfg, e, ["absent"])["available"])

    def test_word_end_cap_before_merging(self):
        # Two histories ending in "c" fill the entire cap before merging.
        bank = HMMBank.monophone(np.full(9, .4))
        lex = Lexicon()
        for w in "abcd":
            lex.add(w, ["x" if w in "ab" else "y"])
        def lp(w, h):
            if w == "</s>":
                return 0 if h == ("d",) else -20
            return {"a": -.5, "b": -.7, "c": -.2, "d": -2}[w]
        m = SimpleNamespace(tree=LexiconTree(lex, dict(x=1, y=2), 0, bank),
                            lm=SimpleNamespace(order=2, logprob=lp))
        e = np.full((6, 9), -np.inf)
        e[np.arange(6), np.arange(3, 9)] = 0.
        for cap, expected in [(0, "a d"), (2, "a c")]:
            cfg = DecoderConfig(beam=math.inf, max_active=0, max_histories=0,
                                sil_prob=0, max_word_ends=cap, lm_scale=1.)
            self.assertEqual(recognize(m, cfg, e)[0].text, expected)

    def test_errors(self):
        r = errors(["a", "b", "c"], ["x", "b"])
        self.assertEqual((r["S"], r["I"], r["D"]), (1, 0, 1))
        self.assertEqual(r["confusion"]["c→∅"], 1)
        self.assertEqual(errors([], ["a"])["I"], 1)
