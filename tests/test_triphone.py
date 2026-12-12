import tempfile
import unittest
from pathlib import Path

import numpy as np

from ruasr.acoustic.gmm import AcousticModel
from ruasr.clustering.statistics import Moments, accumulate, state_runs
from ruasr.clustering.tree import ContextTree, best_split, build_tree
from ruasr.clustering.tying import initialize
from ruasr.config import FeatureConfig, TrainConfig, load_json, save_json
from ruasr.phonetics.context import expand_word, expand_words, encode_words, isolated
from ruasr.phonetics.questions import questions
from ruasr.storage.experiment import Experiment
from ruasr.storage.feature_store import write_store
from ruasr.storage.triphone import save_tied, load_tied, save_moments, load_moments
from ruasr.training.trainer import train_acoustic, frame_alignments


class ContextTest(unittest.TestCase):
    def test_boundaries(self):
        self.assertEqual(expand_words([[1], [1, 1, 2]], 0),
                         [[(-1, 1, -1)], [(-1, 1, 1), (1, 1, 2), (1, 2, -1)]])
        self.assertEqual(expand_word([1, 0, 2], 0), [isolated(i) for i in [1, 0, 2]])
        with self.assertRaises(ValueError):
            expand_word([], 0)

    def test_repeated_and_pauses(self):
        pdf = np.arange(6).reshape(2, 3)
        source = np.array([0, 1, 1, 1])
        seq = [(0, -1), (1, 0), (1, 0), (0, -1), (1, 1), (0, -1)]
        path = np.array([(p, s, pdf[p, s], w) for p, w in seq for s in range(3)], np.int32)
        words = [[1, 2], [3]]
        _, hmm = state_runs(path, words, source, pdf, 0)
        np.testing.assert_array_equal(hmm, [0, 1, 2, 0, 3, 0])
        for col in range(4):
            bad = path.copy()
            bad[4, col] += 1
            with self.assertRaises(ValueError):
                state_runs(bad, words, source, pdf, 0)
        with self.assertRaises(ValueError):
            state_runs(path, [[1], [2, 3]], source, pdf, 0)

    def test_best_gain_with_floor(self):
        x = np.array([[-5., -4., -3.], [-5., -5., -5.], [3., 4., 5.], [4., 4., 4.]])
        masks = np.array([[1, 1, 0], [0, 1, 0], [1, 0, 1], [0, 0, 1]], bool)
        moments = np.column_stack((np.full(4, 3.), x.sum(1), (x*x).sum(1)))

        def likelihood(y):
            var = max(y.var(), 2.)
            return (-.5 * (np.log(2 * np.pi * var) + (y - y.mean())**2 / var)).sum()

        gain, qid = best_split(moments, masks, np.array([2.]), 6, 0)
        self.assertEqual(qid, 1)
        self.assertAlmostEqual(gain, likelihood(x[:2]) + likelihood(x[2:]) - likelihood(x))
        self.assertIsNone(best_split(moments, masks, 2., 7, 0))
        self.assertIsNone(best_split(moments, masks, 2., 6, gain + 1))

    def test_unseen_and_limits(self):
        contexts = np.array([[0, 1, -1], [2, 1, -1]], np.int32)
        q = questions(["a", "t", "b", "sil"])
        m = Moments.zeros(2, 1)
        m.occ[:] = 10
        m.sums[:, 0, 0] = [-30, 30]
        m.sumsq[:, 0, 0] = 100
        obj = build_tree(contexts, m, q, 13, 10)
        self.assertEqual(obj, build_tree(contexts, m, q, 13, 10))
        tree = ContextTree(obj, q)
        self.assertEqual(tree.n_pdf, 13)
        self.assertNotEqual(tree.lookup(contexts[0])[0], tree.lookup(contexts[1])[0])
        self.assertEqual(tree.lookup((0, 1, 1)), tree.lookup(contexts[0]))
        from types import SimpleNamespace
        from ruasr.decoding.token_passing import LexiconTree
        phones = {p: i for i, p in enumerate(tree.phones)}
        bank = SimpleNamespace(transitions=np.ones((4, 5, 5)))
        trie = LexiconTree(SimpleNamespace(prons={"att": ["att"]}), phones, 3, bank, tree)
        self.assertEqual(trie.pdf[7:10], tree.lookup((0, 1, 1)))
        self.assertEqual(ContextTree(build_tree(contexts, m, q, 12, 1), q).n_pdf, 12)
        self.assertEqual(ContextTree(build_tree(contexts, m, q, 20, 11), q).n_pdf, 12)
        with self.assertRaises(ValueError):
            ContextTree(obj, questions(["b", "t", "a", "sil"]))

    def test_question_sides_and_inventory(self):
        phones = ["sil", "a", "m", "mj", "ch", "j", "t", "zh", "sch"]
        entries = questions(phones)["questions"]
        for side in ("left", "right"):
            groups = {q["name"]: set(q["ids"]) for q in entries if q["side"] == side}
            self.assertEqual(groups["boundary"], {-1})
            self.assertEqual(groups["silence"], {0})
            self.assertEqual(groups["soft"], {3, 4, 5, 8})
            self.assertEqual(groups["hard"], {2, 6, 7})
            self.assertEqual(groups["sonorant"], {2, 3, 5})
            self.assertEqual(groups["voiced"], {2, 3, 5, 7})
            self.assertEqual(groups["voiceless"], {4, 6, 8})
            self.assertTrue(all(-1 <= i < len(phones) for g in groups.values() for i in g))

    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = FeatureConfig(n_ceps=2)
            prior = np.zeros(2)
            mono = AcousticModel(["sil", "a", "t", "v"], 6, 2)
            mono.means[9:, 0] = -2
            mono.means[9:, 1] = 2
            words = [[1, 2], [1]]
            expanded = expand_words(words, 0)
            contexts = np.array([*expanded[0], isolated(0), isolated(1)], np.int32)
            ids = encode_words(expanded, {tuple(c): i for i, c in enumerate(contexts)})
            path = np.array([(p, s, 3*p+s, w) for p, w in [(1, 0), (2, 0), (0, -1), (1, 1)]
                             for s in range(3) for _ in range(8)], np.int32)
            np.save(root / "a.npy", path)
            rng = np.random.default_rng(42)
            features = [(str(i), rng.normal(size=(len(path), 6)).astype("f4")) for i in range(3)]
            store = write_store(root / "feats", features, cfg, prior, "test")
            rows = [(uid, ref, root / "a.npy", ids) for uid, ref in store.refs.items()]
            args = (rows, contexts[:, 1], mono.bank.pdf_ids, 2, 6)
            stats = accumulate(*args)
            parallel = accumulate(*args, jobs=2)
            for name in ("occ", "sums", "sumsq"):
                np.testing.assert_allclose(getattr(stats, name), getattr(parallel, name))
            np.testing.assert_array_equal(stats.occ, 24)
            all_x = np.concatenate([x for _, x in features]).astype(float)
            np.testing.assert_allclose(stats.sums.sum((0, 1)), all_x.sum(0))
            np.testing.assert_allclose(stats.sumsq.sum((0, 1)), (all_x**2).sum(0))
            save_moments(root / "stats.npz", stats, contexts, dict(id=1))
            stats = load_moments(root / "stats.npz", contexts, dict(id=1), 6)
            with self.assertRaises(ValueError):
                load_moments(root / "stats.npz", contexts, dict(id=2), 6)
            qs = questions(mono.phones)
            obj = build_tree(contexts, stats, qs, 12, 10)
            tree = ContextTree(obj, qs)
            initial, fallback = initialize(mono, contexts, stats, tree, obj["variance_floor"])
            self.assertEqual(len(fallback), 3)
            np.testing.assert_allclose(initial.vars[fallback], 5)
            self.assertEqual(initial.sil_hmm_id, 2)
            np.testing.assert_array_equal(initial.bank.pdf_ids[0], initial.bank.pdf_ids[3])
            self.assertEqual(initial.bank.transition_ids[0], initial.bank.transition_ids[3])
            target = initial.bank.pdf_ids[0, 0]
            np.testing.assert_allclose(initial.means[target, 0], stats.sums[[0, 3], 0].sum(0) / 48)
            params = TrainConfig(algorithm="baum-welch", mixtures=[1, 2], iters=[1, 1])
            meta = (root / "em", params, cfg, prior, "test")
            run = Experiment(*meta)
            run.initialize_tied(initial)
            data = [(r, w) for _, r, _, w in rows]
            args = (data, mono.phones, 6, params)
            ref = train_acoustic(*args, restored=run.restore(), log=lambda _: None)

            def interrupt(*state):
                run.checkpoint(*state)
                raise InterruptedError

            with self.assertRaises(InterruptedError):
                train_acoustic(*args, restored=run.restore(), on_iteration=interrupt, log=lambda _: None)
            run = Experiment(*meta, resume=True)
            actual = train_acoustic(*args, restored=run.restore(), on_iteration=run.checkpoint, log=lambda _: None)
            self.assertEqual(actual.means.shape, (12, 2, 6))
            for key in ("means", "vars", "weights", "trans_self"):
                np.testing.assert_array_equal(getattr(ref, key), getattr(actual, key))
            save_tied(root, actual, cfg, prior, obj, qs)
            loaded, lookup, _, _ = load_tied(root)
            np.testing.assert_array_equal(lookup.mapping(contexts), actual.bank.pdf_ids)
            np.testing.assert_allclose(loaded.scorer().log_likelihoods(all_x),
                                       actual.scorer().log_likelihoods(all_x), atol=1e-5)
            for _, frames in frame_alignments(loaded, enumerate(data), .3):
                state_runs(frames, ids, np.arange(len(contexts)), loaded.bank.pdf_ids, 2)
            from ruasr.runtime.model import ASRModel
            with self.assertRaisesRegex(FileNotFoundError, "pack --lexicon"):
                ASRModel.load(root)
            (root / "lexicon.txt").write_text("ат a t\nта t a\n", encoding="utf8")
            with self.assertRaisesRegex(FileNotFoundError, "pack --lm"):
                ASRModel.load(root)
            (root / "lm.arpa").write_text("\\1-grams:\n-1 ат\n-1 та\n-1 </s>\n\\end\\\n", encoding="utf8")
            from ruasr.config import DecoderConfig
            rec = ASRModel.load(root).recognizer(DecoderConfig(beam=np.inf))
            x = rng.normal(size=5077).astype("f4")
            rec.accept_waveform(x)
            first = rec.finalize()
            self.assertTrue(np.isfinite(first.score))
            rec.reset()
            i = 0
            while i < len(x):
                size = int(rng.integers(1, 1500))
                rec.accept_waveform(x[i:i+size])
                rec.partial()
                i += size
            second = rec.finalize()
            self.assertEqual((first.words, first.score), (second.words, second.score))
            altered = load_json(root / "tree.json")
            altered["nodes"][0]["pdf"] += 1
            save_json(root / "tree.json", altered)
            with self.assertRaises(ValueError):
                load_tied(root)
            with self.assertRaises(ValueError):
                ASRModel.load(root)
