import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
from e05.lexical import constrained, recognize
from e05.trace import trace, first_loss
from ruasr.acoustic.hmm import HMMBank
from ruasr.config import DecoderConfig
from ruasr.decoding.token_passing import LexiconTree
from ruasr.decoding.lookahead import Preview
from ruasr.language.arpa import ArpaLM, BOS, EOS
from ruasr.phonetics.g2p import Lexicon, all_phones, g2p_word
from ruasr.phonetics.g2p_v2 import G2PV2, project, context, EXTRA
from ruasr.phonetics.questions import questions
from scripts.recipe import recipe


class E08(unittest.TestCase):
    def test_g2p(self):
        g = G2PV2({"молоко":5},{},{})
        self.assertEqual(g.variants("молоко")[0],("m","ax","l","ax","k","o1"))
        self.assertEqual(project(g.variants("молоко")[0]),tuple("malako"))
        self.assertEqual(project(g.variants("тв")[0]),tuple("teve"))
        self.assertEqual(g2p_word("тв"),["t","f"])
        for text,i,v in [("все люди",0,0),("все равно",0,1),("где стоит",1,1),
                         ("сколько стоит",1,0),("новые дома",1,1)]:
            words = text.split()
            self.assertEqual(context(words,i),v)
            self.assertGreater(len(g.variants(words[i])),v)
        self.assertEqual(project(g.variants("все")[1])[-1],"o")

    def test_questions(self):
        phones = all_phones()+EXTRA
        q = {r["name"]:{phones[i] for i in r["ids"]} for r in questions(phones)["questions"]}
        self.assertEqual(q["reduced"],{"ax","ix"})
        self.assertFalse(q["consonant"].intersection(EXTRA))
        self.assertTrue(set(EXTRA)<=q["vowel"])
        self.assertEqual(len(q["stressed"]),6)

    def test_roundtrip(self):
        with TemporaryDirectory() as root:
            path = Path(root)/"lex"
            path.write_text("#@phones ax\n#@choice u 1 1\nx @0.75 a\nx @0.25 ax\ny b\n")
            a = Lexicon.load(path)
            a.save(path)
            b = Lexicon.load(path)
            self.assertEqual(a.__dict__,b.__dict__)
            self.assertEqual(list(b.selected("u",["x","x"])),[("x",0),("x",1)])
            self.assertEqual(b.log_weight("y",0),0.)
            for p in ("nan","0","0.5","1.1"):
                path.write_text(f"x @{p} a\n")
                with self.assertRaises(ValueError):
                    Lexicon.load(path)

    def test_one_weight_per_word(self):
        bank = HMMBank.monophone(np.full(9,.4))
        ids = {"sil":0,"a":1,"b":2}
        am = SimpleNamespace(phones=list(ids),phone_to_id=ids,sil_id=0,bank=bank)
        lex = Lexicon()
        for p in ("a","b"):
            lex.add("x",[p])
        lex.weights["x"] = [.15,.85]
        lm = ArpaLM(2,[{}, {("x",):-.5,(EOS,):-.1},{(BOS,"x"):-.2}],
                    [{},{("x",):-.3},{}])
        tree = LexiconTree(lex,ids,0,bank)
        m = SimpleNamespace(acoustic=am,tree=tree,lm=lm,context_tree=None,lexicon=lex)
        e = np.zeros((6,9))
        e[np.arange(6),[3,4,5,6,7,8]] = 50
        for scale in (0.,3.):
            p = Preview(tree,lm,scale)
            for history in [(BOS,),("x",)]:
                self.assertAlmostEqual(p.best(p.group[0],history),
                                       scale*lm.logprob("x",history)+math.log(.85))
            cfg = DecoderConfig(beam=1e6,max_active=0,max_word_ends=0,max_histories=0,
                                lm_scale=scale,lookahead=True,sil_prob=0)
            h,_ = recognize(m,cfg,e)
            self.assertEqual(h.words,["x","x"])
            r = constrained(m,cfg,e,h.words)
            self.assertAlmostEqual(r["components"]["pronunciation"],math.log(.15*.85))
            self.assertAlmostEqual(r["score"],h.score)
            self.assertAlmostEqual(trace(m,cfg,e,h)["score"],h.score)
            self.assertEqual(first_loss(m,cfg,e,r)["reason"],"retained")

    def test_controls(self):
        for suffix in ("","_smoke"):
            configs = [recipe(f"configs/E08_{name}{suffix}.json") for name in ("v1","v2","extended")]
            for key in ("data","feature_store","lm","seed","algorithm","dev"):
                self.assertEqual(len({c[key] for c in configs}),1)
            for phase in ("mono","tri"):
                self.assertEqual(len({c[phase]["model"] for c in configs}),3)
                for k in ("iterations","mixtures"):
                    self.assertTrue(all(c[phase][k]==configs[0][phase][k] for c in configs))
            self.assertEqual(len({c["tri"]["max_leaves"] for c in configs}),1)
