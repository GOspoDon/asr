from dataclasses import replace
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ruasr.config import FeatureConfig, TrainConfig
from ruasr.storage.experiment import Experiment
from ruasr.storage.feature_store import write_store
from ruasr.training.trainer import train_acoustic


class Resume(unittest.TestCase):
    def test_exact_resume_across_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = FeatureConfig()
            prior = np.zeros(13)
            params = TrainConfig(algorithm="baum-welch", mixtures=[1, 2], iters=[2, 2])
            x = np.random.default_rng(42).normal(size=(120, 39))
            store = write_store(root / "features", [("a", x)], cfg, prior, "data")
            args = ([(store.refs["a"], [[1]])], ["sil", "a"], 39, params)
            ref = train_acoustic(*args, log=lambda _: None)
            meta = (root / "run", params, cfg, prior, "data")
            run = Experiment(*meta)

            def interrupt(*state):
                run.checkpoint(*state)
                if run.step == 2:
                    raise InterruptedError

            with self.assertRaises(InterruptedError):
                train_acoustic(*args, log=lambda _: None, on_iteration=interrupt)
            (run.root / "training.jsonl").write_text("truncated")
            with self.assertRaises(ValueError):
                Experiment(*meta[:-1], "different", resume=True)
            with self.assertRaises(ValueError):
                Experiment(meta[0], replace(params, seed=7), *meta[2:], resume=True)
            resumed = Experiment(*meta, resume=True)
            actual = train_acoustic(*args, log=lambda _: None, on_iteration=resumed.checkpoint,
                                    restored=resumed.restore())
            self.assertEqual([r["stage"] for r in resumed.records], [0, 1, 1, 2, 2])
            self.assertEqual(len((run.root / "training.jsonl").read_text().splitlines()), 4)
            for key in ("means", "vars", "weights", "trans_self"):
                np.testing.assert_array_equal(getattr(ref, key), getattr(actual, key))
            (run.dir / "00004/exact.npz").write_bytes(b"corrupted")
            with self.assertRaises(ValueError):
                Experiment(*meta, resume=True).restore()
