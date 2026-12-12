import tempfile
import unittest
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ruasr.acoustic.gmm import AcousticModel, comp_loglik, logsumexp
from ruasr.acoustic.hmm import HMMBank
from ruasr.config import FeatureConfig, load_json, save_json
from ruasr.storage.acoustic_io import load_acoustic, save_acoustic, _checksum
from ruasr.storage.feature_store import FeatureStore, write_store


def _sum(ref):
    return float(ref.read().sum())


class Storage(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = FeatureConfig()
        self.prior = np.arange(13)
        self.rows = [(str(i), np.full((n, 39), i, np.float32))
                     for i, n in enumerate((2, 3, 10, 4))]

    def store(self, rows=None):
        return write_store(self.root / "features", self.rows if rows is None else rows,
                           self.cfg, self.prior, "audio", shard_mib=0.001)

    def test_mmap(self):
        store = self.store()
        self.assertEqual(len(list((self.root / "features").glob("*.npy"))), 3)
        self.assertEqual(store.refs["1"].offset, 2)
        for i in [3, 1, 0, 2]:
            self.assertIsInstance(store[str(i)], np.memmap)
            self.assertFalse(store[str(i)].flags.writeable)
            np.testing.assert_array_equal(store[str(i)], self.rows[i][1])
        self.assertEqual([len(b) for b in store.batches(3)], [3, 1])
        with ProcessPoolExecutor(2) as pool:
            self.assertEqual(list(pool.map(_sum, store.refs.values())), [x.sum() for _, x in self.rows])

    def test_corruption(self):
        self.store()
        root = self.root / "features"
        with self.assertRaises(ValueError):
            FeatureStore(root, source="changed")
        with self.assertRaises(ValueError):
            FeatureStore(root, cfg=FeatureConfig(cmn_window=1))
        p = root / "index.tsv"
        original = p.read_bytes()
        for bad in (original[:-9], original.replace(b"1\t0\t2", b"1\t0\t999"),
                    original.replace(b"1\t0\t2", b"0\t0\t2")):
            p.write_bytes(bad)
            with self.assertRaises(ValueError):
                FeatureStore(root)
        p.write_bytes(original)
        np.save(root / "shard_00000.npy", np.zeros((5, 38), np.float32))
        with self.assertRaises(ValueError):
            FeatureStore(root)

    def test_interrupted(self):
        def rows():
            yield from self.rows
            raise RuntimeError("interrupted")
        with self.assertRaises(RuntimeError):
            self.store(rows())
        self.assertFalse((self.root / "features").exists())
        self.store()

    def model(self):
        m = AcousticModel(["sil", "a"], 39, 2)
        rng = np.random.default_rng(42)
        m.means[:] = rng.normal(size=m.means.shape)
        m.vars[:] = rng.uniform(.2, 3, m.vars.shape)
        m.weights[:] = [.3, .7]
        m.contexts = np.array([[-1, 0, -1], [-1, 1, -1], [0, 1, 0]])
        m.bank = HMMBank(np.array([[0, 1, 2], [3, 4, 5], [3, 0, 5]]),
                         np.array([0, 1, 1]), m.bank.transitions)
        save_acoustic(self.root, m, self.cfg, self.prior)
        return m

    def test_shared(self):
        m = self.model()
        loaded, cfg, prior, _ = load_acoustic(self.root)
        self.assertEqual(cfg, self.cfg)
        np.testing.assert_array_equal(prior, self.prior)
        np.testing.assert_array_equal(loaded.contexts, m.contexts)
        for name in ("pdf_ids", "transition_ids", "transitions"):
            np.testing.assert_allclose(getattr(loaded.bank, name), getattr(m.bank, name))
        x = np.random.default_rng(7).normal(size=(24, 39))
        ref = logsumexp(comp_loglik(x, m.weights, m.means, m.vars))
        for model in (m, loaded):
            np.testing.assert_allclose(model.scorer().log_likelihoods(x), ref, atol=3e-5, rtol=1e-6)

    def test_invalid_parameters(self):
        self.model()
        p = self.root / "acoustic.npz"
        with np.load(p, allow_pickle=False) as z:
            arrays = dict(z)
        meta = self.root / "config.json"
        for name, value in (("means", np.nan), ("variances", 0), ("weights", .8),
                            ("hmm_pdf_ids", 6), ("hmm_transition_ids", 2),
                            ("transition_matrices", .1), ("hmm_contexts", -2)):
            with self.subTest(name=name):
                bad = arrays[name].copy()
                bad.flat[0] = value
                np.savez(p, **{**arrays, name: bad})
                save_json(meta, dict(load_json(meta), acoustic_sha256=_checksum(self.root)))
                with self.assertRaises(ValueError):
                    load_acoustic(self.root)

    def test_mismatched_metadata(self):
        self.model()
        meta = self.root / "config.json"
        data = load_json(meta)
        data["frontend"]["features"]["cmn_window"] += 1
        save_json(meta, data)
        with self.assertRaises(ValueError):
            load_acoustic(self.root)
        self.model()
        (self.root / "phones.txt").write_text("a\nsil\n")
        with self.assertRaises(ValueError):
            load_acoustic(self.root)
