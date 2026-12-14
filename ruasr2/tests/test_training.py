import itertools
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
from ruasr2.evaluate import evaluate
from ruasr2.network import Network
from ruasr2.objective import (
    cross_entropy,
    forward_backward,
    lf_mmi,
    phone_loop,
    transcript,
)

from ruasr2 import Model, Stream, train


class Math(unittest.TestCase):
    def test_bigram_and_variants(self):
        from ruasr2.graph import bigram, lexicon

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            sentences = [["дом", "кот"], ["кот"]]
            custom = path / "words"
            custom.write_text("дом d o m\nдом d a m\n", encoding="utf8")
            _, lex = lexicon(sentences, custom)
            self.assertEqual(len(lex["дом"]), 2)
            uni, rows, backoff = bigram(sentences, path / "lm.arpa")
            for h, row in rows.items():
                mass = sum(row.get(w, backoff[h] * p) for w, p in uni.items())
                self.assertAlmostEqual(mass, 1)

    def test_graph(self):
        scores = np.random.default_rng(42).normal(size=(3, 3))
        num = transcript(["a"], {"a": [[1], [1, 2]]}, 3)
        den = phone_loop(3)
        for g in (num, den):
            total = 0.0
            occ = np.zeros_like(scores)
            for i, j in itertools.product(range(len(g.src)), repeat=2):
                if g.dst[i] != g.src[j]:
                    continue
                path = [g.src[i], g.dst[i], g.dst[j]]
                idx = np.arange(3), g.pdf[path]
                value = np.exp(
                    g.initial[path[0]]
                    + g.final[path[-1]]
                    + g.weights[i]
                    + g.weights[j]
                    + scores[idx].sum()
                )
                total += value
                occ[idx] += value
            z, post = forward_backward(scores, g)
            self.assertAlmostEqual(z, np.log(total))
            np.testing.assert_allclose(post, occ / total, atol=1e-12)

    def test_gradients(self):
        rng = np.random.default_rng(5)
        model = Network({"width": 4, "rank": 2, "strides": [1, 2]}, 3, 5)
        x = rng.normal(size=(13, 40)) * 50
        num = transcript(["a"], {"a": [[1, 2]]}, 3)
        den = phone_loop(3)
        for objective in (
            lambda s: cross_entropy(s, [0, 1, 1, 2, 0]),
            lambda s: lf_mmi(s, num, den),
        ):
            scores, cache = model.forward(x)
            grad = model.backward(cache, objective(scores)[1])
            for k, param in model.params.items():
                direction = rng.normal(size=param.shape)
                original = param.copy()
                eps = 1e-6
                param[:] = original + eps * direction
                plus = objective(model.forward(x)[0])[0]
                param[:] = original - eps * direction
                minus = objective(model.forward(x)[0])[0]
                param[:] = original
                self.assertAlmostEqual(
                    (plus - minus) / (2 * eps),
                    (grad[k] * direction).sum(),
                    places=5,
                    msg=k,
                )
        cfg = {"optimizer": "sgd", "clip_norm": 5.0}
        losses = []
        for i in range(50):
            s, cache = model.forward(x)
            loss, dy = cross_entropy(s, [0, 1, 1, 2, 0])
            losses.append(loss)
            train.update(model, model.backward(cache, dy), {}, i + 1, 0.05, cfg)
        self.assertLess(losses[-1], losses[0] * 0.5)
        print("CE", losses[0], losses[-1])


def fixture(root):
    cfg = json.loads((Path(__file__).resolve().parents[1] / "train.json").read_text())
    cfg.update(
        data=".",
        run="full",
        network={"width": 16, "rank": 4, "strides": [1]},
        batch_size=2,
        checkpoint_batches=1,
    )
    cfg["schedule"] = [
        {"objective": "ce", "epochs": 25, "lr": 0.01},
        {"objective": "lf_mmi", "epochs": 3, "lr": 0.002},
    ]
    (root / "train.json").write_text(json.dumps(cfg))
    for k in range(4):
        t = np.arange(1440) / 16000
        pattern = [0, 220, 440, 880, 0] if k % 2 else [0, 1500, 440, 3100, 0]
        wave = np.concatenate([0.4 * np.sin(2 * np.pi * f * t) for f in pattern])
        sf.write(root / f"{k}.wav", wave, 16000)
    for name, pair in [
        ("wav.scp", None),
        ("text", ["дом", "кот"]),
        ("utt2spk", ["a", "b"]),
        ("phones", ["d o m", "k o t"]),
    ]:
        (root / name).write_text(
            "".join(
                f"{i} " + (pair[i % 2] if pair else f"{i}.wav") + "\n" for i in range(4)
            ),
            encoding="utf8",
        )
    return cfg


class Pipeline(unittest.TestCase):
    def test_resume_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = fixture(root)
            path = root / "train.json"
            full = train.train(path)
            cfg["run"] = "split"
            path.write_text(json.dumps(cfg))
            real = train.save

            def stop(*args):
                real(*args)
                if args[-1] == 3:
                    raise InterruptedError

            with patch.object(train, "save", stop), self.assertRaises(InterruptedError):
                train.train(path)
            result = train.train(path, True)
            with (
                np.load(full / "weights.npz") as a,
                np.load(result / "weights.npz") as b,
            ):
                for k in a.files:
                    np.testing.assert_array_equal(a[k], b[k])
            model = Model(result)
            evaluate(model, root, root / "report.json")
            rows = json.loads((root / "report.json").read_text(encoding="utf8"))
            self.assertEqual(len(rows), 4)
            for row in rows:
                self.assertEqual(row["hyp"], row["ref"])
                self.assertEqual(
                    row["phones"],
                    ["d", "o", "m"] if row["ref"] == "дом" else ["k", "o", "t"],
                )
            x = train.audio(root / "0.wav")
            stream = Stream(model, False)
            stream.accept(x)
            base = stream.flush()
            for chunk in np.array_split(x, 37):
                stream.accept(chunk)
            self.assertEqual(stream.flush(), base)
            del stream, model
            self.assertTrue(base)
            cfg["seed"] += 1
            path.write_text(json.dumps(cfg))
            with self.assertRaises(ValueError):
                train.train(path, True)
            cfg.update(run="continued", initial_model="split/model")
            cfg["schedule"] = [{"objective": "lf_mmi", "epochs": 1, "lr": 0.001}]
            path.write_text(json.dumps(cfg))
            Model(train.train(path))
            meta = result / "manifest.json"
            data = json.loads(meta.read_text())
            data["version"] += 1
            meta.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                Model(result)
