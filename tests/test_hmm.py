import itertools
import unittest

import numpy as np

from ruasr.acoustic.gmm import logsumexp
from ruasr.training.alignment import build_graph, compile_graph, forward_backward, uniform_path, viterbi
from ruasr.acoustic.hmm import HMMBank


class TestGraph(unittest.TestCase):
    def test_exhaustive(self):
        # Independent duration model: two one-state words and three possible pauses.
        p = .35
        loops = np.array([.3, .7, .4])
        bank = HMMBank.monophone(loops, 1)
        bank.pdf_ids[2] = 1
        g = compile_graph([[1], [2]], 0, bank, p)
        np.testing.assert_array_equal(g.pid, [0, 1, 0, 1, 0])
        np.testing.assert_array_equal(g.tid, [0, 1, 0, 2, 0])
        mass = np.exp(g.final_lp)
        np.add.at(mass, g.src, np.exp(g.lp))
        np.testing.assert_allclose(mass, 1)
        self.assertAlmostEqual(np.exp(g.init_lp).sum(), 1)
        for T in range(2, 8):
            x = np.random.default_rng(T).normal(size=(T, 2))[:, g.pid]
            gamma = np.zeros_like(x)
            xi = np.zeros((T - 1, len(g.src)))
            arcs = {pair: i for i, pair in enumerate(zip(g.src, g.dst))}
            total, best = 0., 0.
            for path in itertools.combinations_with_replacement(range(5), T):
                if 1 not in path or 3 not in path:
                    continue
                prob = np.exp(x[np.arange(T), path].sum())
                for j, loop in enumerate(loops[g.tid]):
                    d = path.count(j)
                    if j % 2 == 0:
                        prob *= p if d else 1 - p
                    if d:
                        prob *= loop ** (d - 1) * (1 - loop)
                total += prob
                gamma[np.arange(T), path] += prob
                for t, pair in enumerate(zip(path, path[1:])):
                    xi[t, arcs[pair]] += prob
                if prob > best:
                    best, expected = prob, path
            z, post, pairs = forward_backward(g, x)
            actual, score = viterbi(g, x)
            self.assertAlmostEqual(z, np.log(total))
            self.assertAlmostEqual(score, np.log(best))
            np.testing.assert_array_equal(actual, expected)
            np.testing.assert_allclose(post, gamma / total)
            np.testing.assert_allclose(pairs, xi / total)
            np.testing.assert_allclose(post.sum(1), 1)
            np.testing.assert_allclose(pairs.sum(1), 1)

    def test_short(self):
        for p, minimum in [(0, 6), (.3, 6), (1, 15)]:
            g = build_graph([[1], [1]], 0, np.full(6, .6), p)
            self.assertEqual(g.n_min_frames, minimum)
            for T in range(minimum + 9):
                path = uniform_path(g, T)
                x = np.full((T, len(g.pid)), -1000.)
                if T < minimum:
                    self.assertIsNone(path)
                    self.assertEqual(viterbi(g, x), (None, -np.inf))
                    z, gamma, xi = forward_backward(g, x)
                    self.assertEqual(z, -np.inf)
                    self.assertFalse(gamma.any() or xi.any())
                else:
                    x[:] = -np.inf
                    x[np.arange(T), path] = -1000.
                    np.testing.assert_array_equal(viterbi(g, x)[0], path)
                    z, gamma, _ = forward_backward(g, x)
                    self.assertTrue(np.isfinite(z))
                    np.testing.assert_allclose(gamma.sum(1), 1)

    def test_blocked(self):
        self.assertEqual(logsumexp([-np.inf, -np.inf]), -np.inf)
        for loop, T in [(1., 3), (0., 4)]:
            g = build_graph([[0]], 0, np.full(3, loop), 0)
            self.assertIsNone(uniform_path(g, T))
            x = np.zeros((T, 3))
            self.assertEqual(viterbi(g, x), (None, -np.inf))
            z, gamma, xi = forward_backward(g, x)
            self.assertEqual(z, -np.inf)
            self.assertFalse(gamma.any() or xi.any())

    def test_validation(self):
        for value in [-.1, 1.1, np.nan]:
            with self.assertRaises(ValueError):
                HMMBank.monophone([value] * 3)
        a = HMMBank.monophone([.5] * 3).transitions
        a[0, 1, 2:4] = [.4, .1]
        with self.assertRaises(ValueError):
            HMMBank(np.array([[0, 1, 2]]), np.array([0]), a)
