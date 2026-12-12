import unittest

import numpy as np

from ruasr.acoustic.gmm import AcousticModel, comp_loglik
from ruasr.training.alignment import compile_graph
from ruasr.config import TrainConfig
from ruasr.acoustic.hmm import HMMBank
from ruasr.training.trainer import Stats, _process_utt, accumulate_bw, update_model


class TestEM(unittest.TestCase):
    def test_tied(self):
        bank = HMMBank.monophone([.4], 1)
        tied = HMMBank(np.array([[0], [0]]), np.array([0, 0]), bank.transitions)
        g = compile_graph([[0, 1]], 0, tied, 0)
        x = np.arange(5.)[:, None]
        st = Stats(1, 2, 1)
        comp = np.log(np.tile([.25, .75], (5, 1, 1)))
        accumulate_bw(x, g, np.array([0]), np.array([0, 0]), comp, st)
        np.testing.assert_allclose(st.occ, [[1.25, 3.75]])
        np.testing.assert_allclose(st.sx.ravel(), [2.5, 7.5])
        np.testing.assert_allclose(st.sxx.ravel(), [7.5, 22.5])
        np.testing.assert_allclose(st.n_self, [3])
        np.testing.assert_allclose(st.n_fwd, [2])

    def test_likelihood_and_em(self):
        m = AcousticModel(["sil", "a"], 2)
        m.split_mixtures()
        x = np.random.default_rng(42).normal(size=(80, 2))
        ref = np.log(.5) - np.log(2 * np.pi) - .5 * ((x + .2) ** 2).sum(1)
        np.testing.assert_allclose(comp_loglik(x, m.weights, m.means, m.vars)[:, 0, 0], ref)
        cfg = TrainConfig(algorithm="baum-welch", sil_prob=0, min_comp_occ=0, var_floor_ratio=0)
        prev = -np.inf
        for _ in range(8):
            st = Stats(6, 2, 2)
            _process_utt(x, [[1]], dict(vars(m), sil_id=0), cfg, st, False)
            self.assertAlmostEqual(st.occ.sum(), len(x))
            self.assertAlmostEqual(st.n_fwd.sum(), 3)
            self.assertGreaterEqual(st.score, prev - 1e-9)
            prev = st.score
            update_model(m, st, cfg, np.ones(2))
            np.testing.assert_allclose(m.weights.sum(1), 1)
            self.assertTrue(np.all(m.vars > 0))

    def test_floor_and_sparse_component(self):
        m = AcousticModel(["sil"], 1, 2)
        st = Stats(3, 2, 1)
        st.occ[0] = [10, 1]
        update_model(m, st, TrainConfig(), np.ones(1))
        np.testing.assert_allclose(m.vars[0, :, 0], [.02, 1])
        np.testing.assert_allclose(m.weights[1:], .5)
