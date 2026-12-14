import math
from dataclasses import replace
from itertools import combinations, product
import unittest

import numpy as np
from ruasr.acoustic.gmm import AcousticModel
from ruasr.config import DecoderConfig, FeatureConfig
from ruasr.language.arpa import ArpaLM, BOS, EOS
from ruasr.phonetics.g2p import Lexicon
from ruasr.runtime.model import ASRModel, recognize_waveform
from .decoder import EmptyDecoder, recognizer


def tiny():
    am = AcousticModel(["sil","a"],39)
    am.trans_self = [.6,.4,.7,.45,.5,.5]
    lex = Lexicon()
    lex.add("а",["a"])
    lm = ArpaLM(3,[{}, {("а",):-.6,(EOS,):-.8},
                   {(BOS,EOS):-1.9,(BOS,"а"):-.2}, {("а","а",EOS):-.4}], [{},{},{},{}])
    return ASRModel(am,lex,lm,FeatureConfig(),np.zeros(13))


def exhaustive(model,cfg,e):
    # Enumerate word counts, pause choices and positive state durations.
    loops = model.acoustic.trans_self
    n = len(e)
    best = -math.inf
    for k in range(n//3+1):
        hist = (BOS,BOS)
        language = k*cfg.word_penalty
        for w in ["а"]*k+[EOS]:
            language += cfg.lm_scale*model.lm.logprob(w,hist)
            hist = hist[1],w
        for flags in product([0,1],repeat=k+1):
            p = math.prod(cfg.sil_prob if pause else 1-cfg.sil_prob for pause in flags)
            if p==0:
                continue
            states = []
            for i,pause in enumerate(flags):
                if pause:
                    states.extend([0,1,2])
                if i<k:
                    states.extend([3,4,5])
            start = language+math.log(p)
            if not states:
                if n==0:
                    best = max(best,start)
                continue
            for cuts in combinations(range(1,n),len(states)-1):
                value = start
                for s,a,b in zip(states,(0,*cuts),(*cuts,n)):
                    value += e[a:b,s].sum()+(b-a-1)*math.log(loops[s])+math.log1p(-loops[s])
                best = max(best,value)
    return best


class Empty(unittest.TestCase):
    def setUp(self):
        self.m = tiny()
        self.cfg = DecoderConfig().preset("e06")

    def decode(self,e,cfg=None):
        d = EmptyDecoder(self.m.tree,self.m.lm,cfg or self.cfg)
        d.advance(e)
        return d.finalize()

    def test_exact(self):
        rng = np.random.default_rng(42)
        for n in (0,1,2,3,6,9,12):
            e = rng.normal(0,4,(n,6))
            for p in (0,.3,1):
                cfg = replace(self.cfg,beam=1e8,max_active=0,max_word_ends=0,max_histories=0,
                              sil_prob=p,lm_scale=1.5,word_penalty=-.4)
                expected = exhaustive(self.m,cfg,e)
                for ahead,merge in product([True,False],repeat=2):
                    actual = self.decode(e,replace(cfg,lookahead=ahead,recombine_first=merge))
                    self.assertAlmostEqual(actual.score,expected,places=8)

    def test_pruned_and_reset(self):
        e = np.zeros((9,6))
        e[0,3] = 50
        e[1:,3:] = -100
        cfg = replace(self.cfg,max_active=1,beam=.01,max_histories=1,max_word_ends=1)
        d = EmptyDecoder(self.m.tree,self.m.lm,cfg)
        d.advance(e)
        self.assertAlmostEqual(d.finalize().score,exhaustive(self.m,cfg,e))
        self.assertEqual(d.finalize().words,[])
        d.reset()
        self.assertAlmostEqual(d.finalize().score,math.log(.7)-19)
        d.advance(e[:2])
        self.assertEqual(d.finalize().score,-math.inf)

    def test_words(self):
        for states,count in [([0]*80+[1]+[0]*80,1),([1,0,1],2),([1,1,1],3)]:
            e = np.full((len(states)*3,6),-100.)
            for i,phone in enumerate(states):
                if not phone:
                    e[i*3:i*3+3,:3] = 0.
                    continue
                for j in range(3):
                    e[i*3+j,phone*3+j] = 0.
            self.assertEqual(self.decode(e).words,["а"]*count)

    def test_waveforms(self):
        class Silence:
            def log_likelihoods(self,x):
                return np.tile([0.,0.,0.,-50.,-50.,-50.],(len(x),1))
        self.m.set_scorer(Silence())
        rec = recognizer(self.m,self.cfg)
        for x in (np.zeros(0),np.zeros(16000),np.random.default_rng(42).normal(0,.001,16000)):
            scores = []
            for block in (17,50,123):
                r = recognize_waveform(rec,x.astype("f4"),block)
                self.assertEqual(r.text,"")
                self.assertTrue(math.isfinite(r.score))
                scores.append(r.score)
            self.assertEqual(len(set(scores)),1)

    def test_paired_replay(self):
        from .compare import replay, Tap
        self.m.set_scorer(Tap(self.m.scorer))
        pair = replay(self.m,self.cfg,np.zeros(16000,dtype="f4"),[(0,16000)],"",[(0,1)],True)
        self.assertTrue(pair["old"]["parts"][0]["hyp"])
        self.assertTrue(math.isfinite(pair["new"]["parts"][0]["empty_score"]))
