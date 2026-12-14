import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from e10.filter_lm import blocked
from e11.mix import Mixture, MixedPreview
from e11.prepare import valid
from e11.report import measure, ppl
from e11.train import count, write
from ruasr.acoustic.hmm import HMMBank
from ruasr.decoding.token_passing import LexiconTree
from ruasr.language.arpa import ArpaLM, BOS, EOS
from ruasr.language.ngram import NGramLM


def build(phrases, words):
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/"tiny.arpa"
        lm = count(phrases, words, reserve_unseen=True)
        write(lm, words, path)
        return ArpaLM.load(str(path))


class TestGeneralLanguage(unittest.TestCase):
    def test_control(self):
        exclude = blocked(["Всё хорошо у нас дома.", "Это наш дом!"])
        for s in ["Все хорошо у нас дома", "Утром всё хорошо у нас дома было",
                  "это наш дом", "В 2020 году он приехал", "Сегодня hello опять"]:
            self.assertIsNone(valid(s, exclude))
        self.assertEqual(valid("Кто стучится в дверь?", exclude), "кто стучится в дверь")

    def test_equivalent_to_kn(self):
        sentences = [list("abc"),list("cca"),list("cab"),list("axbc"),list("abc"),[]]
        for cap in (0,3):
            ref = NGramLM.train(sentences, max_vocab=cap)
            vocab = ref.vocab()
            new = count(iter(sentences), vocab)
            self.assertEqual(ref.counts,new.counts)
            lm = build(sentences, vocab)
            self.assertEqual(lm.vocab(),vocab)
            for h in [(),(BOS,BOS),(BOS,"a"),("a",),("a","b"),("b","c"),("x","b")]:
                for w in vocab+[EOS]:
                    self.assertAlmostEqual(ref.logprob(w,h),lm.logprob(w,h),places=8)
                self.assertAlmostEqual(sum(math.exp(lm.logprob(w,h)) for w in vocab+[EOS]),1.)

    def test_continuation_after_rejected_word(self):
        data = [["a","x","b"],["a","y","b"],["a","z","b"]]
        ref = NGramLM.train(data, max_vocab=2)
        actual = count(data, ["a","b"])
        self.assertEqual(ref.counts, actual.counts)
        self.assertEqual(ref.sentence_logprob(["a","b"]), actual.sentence_logprob(["a","b"]))
        self.assertNotIn(("a","b"), actual.counts[2])
        self.assertNotIn(("b",), actual.counts[1])
        expanded = build(data,["a","b"])
        self.assertIn("b",expanded.vocab())
        self.assertAlmostEqual(sum(math.exp(expanded.logprob(w)) for w in ["a","b",EOS]),1.)

    def test_expanded_support_and_exact_preview(self):
        old = build([list("abc"),list("aca"),list("aa")],list("abc"))
        new = build([list("ddc"),list("cab"),list("dxab")],list("abcde"))
        lm = Mixture(old,new)
        lex = SimpleNamespace(prons={"a":["x"],"b":["xy"],"c":["y"],"d":["yx"],"e":["xx"]})
        tree = LexiconTree(lex, dict(x=1,y=2), 0, HMMBank.monophone(np.full(9,.4)))
        preview = MixedPreview(tree,lm,10.)
        for h in [(BOS,BOS),(BOS,"d"),("c","a"),("q","d"),("d","d"),("b",),()]:
            self.assertAlmostEqual(sum(math.exp(lm.logprob(w,h)) for w in [*lex.prons,EOS]),1.)
            self.assertAlmostEqual(lm.logprob("d",h),new.logprob("d",h)-math.log(2))
            for j,(lo,hi,_) in enumerate(preview.branches):
                expected = max((10*lm.logprob(w,h) for w in preview.words[lo:hi]),default=-math.inf)
                self.assertAlmostEqual(preview.best(j,h),expected)

    def test_metrics(self):
        row = dict(ref="мой дом",hyp="мой сад",proc=1.,audio=2.,final=.01,block=.05,failed=False)
        stats = measure([row])
        self.assertEqual(stats["wer"],50.)
        self.assertEqual(stats["rtf"],.5)
        self.assertEqual(stats["S"],1)
        lm = build([list("abc")],list("abc"))
        self.assertEqual(ppl(lm,["a x b"],set("abc"))[1],3)
