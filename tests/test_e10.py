from dataclasses import replace
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from e05.record import accept
from e10.general import check
from e10.filter_lm import blocked, clean
from ruasr.acoustic.gmm import AcousticModel
from ruasr.acoustic.hmm import HMMBank
from ruasr.config import FeatureConfig, TrainConfig, load_json, save_json
from ruasr.data.kaldi import Utt, _resolve
from ruasr.evaluation.conditional import reference
from ruasr.phonetics.g2p import Lexicon
from ruasr.storage.experiment import Experiment
from ruasr.storage.feature_store import FeatureStore, source_key, write_store
from ruasr.training.trainer import Stats, update_model


class Stability(unittest.TestCase):
    def test_limit(self):
        from argparse import Namespace
        from ruasr.cli.main import _load
        from ruasr.config import DecoderConfig

        with patch("ruasr.runtime.model.ASRModel.load") as load:
            load.return_value.decoder_cfg = DecoderConfig()
            args = Namespace(model="tiny", max_active=0)
            with self.assertRaisesRegex(ValueError, "allow-unbounded"):
                _load(args)
            args.allow_unbounded = True
            self.assertEqual(_load(args)[1].max_active, 0)

    def test_loops(self):
        model = AcousticModel(["sil", "a"], 2)
        old = model.trans_self.copy()
        stats = Stats(6, 1, 2)
        stats.n_self[:3] = [100, 0, .25]
        stats.n_fwd[1] = 100
        update_model(model, stats, TrainConfig(algorithm="baum-welch"), np.ones(2))
        np.testing.assert_allclose(model.trans_self[:3], [.95, .05, .6])
        np.testing.assert_equal(model.trans_self[3:], old[3:])
        with self.assertRaisesRegex(ValueError, "unreachable"):
            HMMBank.monophone([1.], 1).check_reachable()

    def test_resume(self):
        for version in (2, 3):
            with TemporaryDirectory() as tmp:
                cfg = TrainConfig()
                args = FeatureConfig(), np.zeros(13), {"data": "a"}
                Experiment(tmp, cfg, *args)
                path = Path(tmp)/"config.json"
                meta = load_json(path)
                meta.update(version=version, numpy="old")
                save_json(path, meta)
                with patch.dict(os.environ, OPENBLAS_NUM_THREADS="98"), self.assertWarnsRegex(UserWarning, "numpy"):
                    Experiment(tmp, cfg, *args, resume=True)
                with self.assertWarns(UserWarning), self.assertRaisesRegex(ValueError, "training.seed"):
                    Experiment(tmp, replace(cfg, seed=7), *args, resume=True)

    def test_store(self):
        with TemporaryDirectory() as tmp:
            src = Path(tmp)/"a"
            src.write_bytes(b"audio")
            rows = [Utt("a", str(src))]
            root = Path(tmp)/"features"
            write_store(root, [("a", np.zeros((3, 39)))], FeatureConfig(), np.zeros(13),
                        source_key(rows), layout=source_key(rows, ignore_mtime=True))
            os.utime(src, (1000000000, 1000000000))
            with self.assertRaises(ValueError):
                FeatureStore.for_rows(root, rows)
            with self.assertWarns(UserWarning):
                FeatureStore.for_rows(root, rows, trust_cache=True)
            src.write_bytes(b"larger")
            with self.assertRaises(ValueError):
                FeatureStore.for_rows(root, rows, trust_cache=True)
            src.write_bytes(b"audio")
            np.save(root/"shard_00000.npy", np.ones((3, 39), dtype="f4"))
            with self.assertWarns(UserWarning), self.assertRaisesRegex(ValueError, "contents"):
                FeatureStore.for_rows(root, rows, trust_cache=True)

    def test_prompts(self):
        exclude = blocked(["Всё хорошо. Завтра утром я пойду в магазин."])
        lines = ["Все хорошо", "Да завтра утром я пойду в магазин", "Добрый день! Добрый день."]
        self.assertEqual(list(clean(lines, exclude)), ["добрый день"])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"README.md").touch()
            self.assertEqual(Path(_resolve(tmp, "README.md")), root/"README.md")
            audio = np.full(16000, .2, dtype="f4")
            accept(root, "first", "дом", "s01", audio, {})
            check(root)
            accept(root, "second", "дом", "s02", audio, {})
            with self.assertRaises(ValueError):
                check(root)

    def test_context(self):
        lex = Lexicon()
        for p in (["a"], ["i"]):
            lex.add("все", p)
        lex.weights["все"] = [.8, .2]
        self.assertEqual(reference(["все"], lex), [("a",)])
        self.assertEqual(reference(["все"], lex, True), [("i",)])
