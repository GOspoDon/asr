import json
import unittest
import numpy as np

from ruasr.acoustic.gmm import AcousticModel
from ruasr.config import FeatureConfig
from ruasr.language.arpa import ArpaLM, EOS
from ruasr.phonetics.g2p import Lexicon
from ruasr.runtime.model import ASRModel
from .run import GRID, SR, Tap, analyze, blank, segments, synthetic


class Checks(unittest.TestCase):
    def test_quiet(self):
        for name,x,_,_ in synthetic():
            self.assertEqual(list(segments(x)),[],name)
        self.assertEqual(len(set(GRID)),8)

    def test_boundaries(self):
        tone = np.full(SR//5,.1,dtype="f4")
        for t,n in ((.4,1),(1.,2)):
            x = np.concatenate([blank(.5),tone,blank(t),tone,blank(1)])
            spans = list(segments(x))
            self.assertEqual(len(spans),n)
            self.assertEqual(spans[0][0],round(.26*SR))
            self.assertTrue(all(i<j<=len(x) for i,j in spans))

    def test_nonempty_final(self):
        am = AcousticModel(["sil","a"],39)
        lex = Lexicon()
        lex.add("а",["a"])
        lm = ArpaLM(1,[{}, {("а",):-.7,(EOS,):-.7}],[{},{}])
        m = ASRModel(am,lex,lm,FeatureConfig(),np.zeros(13))

        class Scorer:
            def log_likelihoods(self,features):
                return np.tile([0.,0.,0.,-5.,-5.,-5.],(len(features),1))

        m.set_scorer(Tap(Scorer()))
        row = analyze(m.recognizer(mode="e06"),blank(1),0,[(0,1)],"")
        self.assertEqual(row["acoustic"]["sil_wins"],1)
        self.assertEqual(row["hyp"],"а")
        self.assertGreater(row["acoustic"]["only_sil"],row["score"])
        self.assertTrue(row["hyp_path"]["words"][0]["inside"])
        self.assertAlmostEqual(row["hyp_path"]["advantage"],0)
        json.dumps(row,allow_nan=False)
