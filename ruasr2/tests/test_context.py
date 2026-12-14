import json
import unittest

import numpy as np

from ruasr2.context import Stats, contexts, fit_tree, lookup


class ContextTests(unittest.TestCase):
    def test_contexts(self):
        self.assertEqual(contexts([1, 2, 1]),
                         [(-1, 1, 2), (1, 2, 1), (2, 1, -1)])

    def test_split(self):
        rng = np.random.default_rng(42)
        stats = {(-1, 1, 2): Stats.from_frames(rng.normal(-4, 1, (100, 3))),
                 (2, 1, 2): Stats.from_frames(rng.normal(4, 1, (100, 3))),
                 (1, 1, 2): Stats.from_frames(rng.normal(4, 1, (100, 3)))}
        tree = fit_tree(stats, 3, max_pdfs=4, min_frames=50)
        self.assertEqual(tree["pdf_count"], 4)
        self.assertNotEqual(lookup(tree, (-1, 1, 2)), lookup(tree, (2, 1, 2)))
        self.assertEqual(lookup(tree, (1, 1, 2)), lookup(tree, (2, 1, 2)))
        self.assertEqual(lookup(tree, (-1, 2, -1)), 2)
        self.assertEqual(lookup(tree, (-1, 0, -1)), 0)
        restored = json.loads(json.dumps(tree))
        self.assertEqual(tree, restored)
        self.assertEqual(tree, fit_tree(dict(reversed(list(stats.items()))),
                                       3, max_pdfs=4, min_frames=50))
        self.assertEqual(fit_tree(stats, 3, min_frames=201)["pdf_count"], 3)
        for l in range(-1, 3):
            for r in range(-1, 3):
                self.assertIn(lookup(tree, (l, 1, r)), (1, 3))

    def test_statistics(self):
        x = np.arange(24, dtype=float).reshape(8, 3)
        a = Stats.from_frames(x[:3]) + Stats.from_frames(x[3:])
        b = Stats.from_frames(x)
        self.assertEqual(a.count, b.count)
        np.testing.assert_array_equal(a.total, b.total)
        np.testing.assert_array_equal(a.square, b.square)
        self.assertAlmostEqual(a.likelihood(1e-4), b.likelihood(1e-4))


    def test_alignment_statistics(self):
        from ruasr2.context import accumulate_alignment
        from ruasr2.objective import transcript, viterbi

        graph = transcript(["w"], {"w": [[1, 2, 1]]}, 3)
        scores = np.full((3, 3), -100.0)
        scores[np.arange(3), [1, 2, 1]] = 10
        path, _ = viterbi(scores, graph, return_states=True)
        np.testing.assert_array_equal(graph.pdf[path], [1, 2, 1])
        self.assertNotEqual(path[0], path[2])
        frames = np.array([[1., 2.], [3., 4.], [5., 6.]])
        stats = {}
        accumulate_alignment(stats, graph, path, frames)
        accumulate_alignment(stats, graph, path, frames)
        self.assertEqual(sum(s.count for s in stats.values()), 6)
        np.testing.assert_array_equal(stats[(-1, 1, 2)].total, [2, 4])
        np.testing.assert_array_equal(stats[(2, 1, -1)].total, [10, 12])
