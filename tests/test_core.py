import math
import os
import random
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ruasr.language.arpa import BOS, EOS, ArpaLM  # noqa: E402
from ruasr.audio.io import StreamResampler, resample  # noqa: E402
from ruasr.config import FeatureConfig  # noqa: E402
from ruasr.audio.endpoint import Segmenter  # noqa: E402
from ruasr.features.frontend import FeatureExtractor  # noqa: E402
from ruasr.phonetics.g2p import g2p_word, normalize_text, tokens_pronounceable  # noqa: E402
from tools.legacy.htk_features import MFCC_0_D_A_Z, read_htk, write_htk  # noqa: E402
from tools.legacy.htk_hmm import read_hmmdefs, write_hmmdefs  # noqa: E402
from ruasr.data.kaldi import Utt, load_data_dir, write_data_dir  # noqa: E402
from ruasr.language.ngram import NGramLM  # noqa: E402
from ruasr.evaluation.metrics import cer, edit_ops, wer  # noqa: E402


class TestFeatures(unittest.TestCase):
    def test_shape_and_chunk_invariance(self):
        x = (np.random.RandomState(0).randn(16000 * 3) * 0.1).astype(np.float32)
        cfg = FeatureConfig()
        full = FeatureExtractor(cfg).extract(x)
        self.assertEqual(full.shape[1], 39)
        # Pre-refactor reference, NumPy 2.2.4.
        np.testing.assert_allclose(full[100, ::5], [-19.53268, -9.010905, 6.361561, -.5462816,
                                                  2.8148346, .23920737, .15906541, -1.1164495],
                                   atol=1e-4)
        fe, parts, i = FeatureExtractor(cfg), [], 0
        for n in [1, 777, 1600, 5000, 333, 16000]:
            parts.append(fe.accept(x[i:i + n])); i += n
        parts += [fe.accept(x[i:]), fe.flush()]
        chunked = np.concatenate([p for p in parts if len(p)])
        self.assertEqual(full.shape, chunked.shape)
        self.assertLess(np.abs(full - chunked).max(), 1e-4)

    def test_order_c0_last(self):
        x = (np.random.RandomState(1).randn(8000) * 0.1).astype(np.float32)
        fe = FeatureExtractor(FeatureConfig(cmn_window=0))
        static = fe.static_frames(x)                       # c0..c12
        out = fe.extract(x)
        # внутри блока [c1..c12, c0]: последний элемент статического блока = c0
        np.testing.assert_allclose(out[2:-2, 12], static[2:len(out) - 2 + 0][:len(out) - 4, 0], atol=1e-3)


class TestFormats(unittest.TestCase):
    def test_htk_features(self):
        x = np.random.RandomState(0).randn(11, 39).astype(np.float32)
        with tempfile.TemporaryDirectory() as d:
            write_htk(os.path.join(d, "a.mfc"), x)
            y, period, kind = read_htk(os.path.join(d, "a.mfc"))
            self.assertEqual(os.path.getsize(os.path.join(d, "a.mfc")), 12 + 11 * 39 * 4)
        np.testing.assert_array_equal(x, y)
        self.assertAlmostEqual(period, 0.01)
        self.assertEqual(kind, MFCC_0_D_A_Z)
        self.assertEqual(MFCC_0_D_A_Z, 11014)

    def test_hmmdefs(self):
        rng = np.random.RandomState(0)
        S, M, D = 6, 3, 39
        w = rng.uniform(.1, 1, (S, M)); w /= w.sum(1, keepdims=True)
        mu, vr, ts = rng.randn(S, M, D), rng.uniform(.5, 2, (S, M, D)), rng.uniform(.3, .9, S)
        with tempfile.TemporaryDirectory() as d:
            write_hmmdefs(os.path.join(d, "h"), ["sil", "a"], w, mu, vr, ts)
            ph, w2, m2, v2, t2, kind = read_hmmdefs(os.path.join(d, "h"))
        self.assertEqual((ph, kind), (["sil", "a"], "MFCC_0_D_A_Z"))
        for a, b in ((w, w2), (mu, m2), (vr, v2), (ts, t2)):
            np.testing.assert_allclose(a, b, rtol=1e-7)

    def test_kaldi_data_dir(self):
        with tempfile.TemporaryDirectory() as d:
            write_data_dir(d, [Utt("b", "/x/b.wav", "два", "s1"), Utt("a", "/x/a.wav", "один", "s1")])
            u = load_data_dir(d, need_text=True)
            self.assertEqual([(x.id, x.text) for x in u], [("a", "один"), ("b", "два")])   # отсортировано


class TestAudio(unittest.TestCase):
    def test_stream_resampler(self):
        t = np.arange(44100 * 2) / 44100
        x = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
        r = StreamResampler(44100, 16000)
        out = np.concatenate([r.process(x[i:i + 4410]) for i in range(0, len(x), 4410)])
        ref = resample(x, 44100, 16000)
        n = min(len(out), len(ref)) - 200
        self.assertLess(np.abs(out[500:n] - ref[340:n - 160]).max(), 0.02)   # фиксированная задержка 10 мс


class TestText(unittest.TestCase):
    def test_g2p(self):
        self.assertEqual(g2p_word("дом"), ["d", "o", "m"])
        self.assertEqual(g2p_word("хлеб"), ["h", "lj", "e", "p"])
        self.assertEqual(g2p_word("ёж"), ["j", "o", "sh"])
        self.assertIsNone(g2p_word("abc"))

    def test_normalize(self):
        self.assertEqual(normalize_text("Привет, мир! Из-за дома."), ["привет", "мир", "из", "за", "дома"])
        self.assertFalse(tokens_pronounceable(normalize_text("в 2020 году")))


class TestMetrics(unittest.TestCase):
    def test_cer_wer(self):
        self.assertEqual(edit_ops("кот", "кит"), (1, 0, 0))
        self.assertEqual(edit_ops("кот", "ко"), (0, 1, 0))
        self.assertEqual(edit_ops("ко", "кот"), (0, 0, 1))
        self.assertAlmostEqual(cer(["привет"], ["привит"]), 1 / 6)
        self.assertAlmostEqual(wer(["а б в"], ["а в"]), 1 / 3)


class TestLM(unittest.TestCase):
    def test_arpa_equals_trained_model(self):
        rnd = random.Random(0)
        W = [f"w{i}" for i in range(12)]
        sents = [[rnd.choice(W) for _ in range(rnd.randint(1, 6))] for _ in range(300)]
        for order in (2, 3):
            lm = NGramLM.train(sents, order=order)
            with tempfile.TemporaryDirectory() as d:
                lm.write_arpa(os.path.join(d, "l.arpa.gz"))
                a = ArpaLM.load(os.path.join(d, "l.arpa.gz"))
            worst = 0.0
            for _ in range(200):
                hist = [BOS] * (order - 1)
                for w in [rnd.choice(W) for _ in range(rnd.randint(0, 5))] + [EOS]:
                    worst = max(worst, abs(lm.logprob(w, hist) - a.logprob(w, hist)))
                    hist = (hist + [w])[-(order - 1):]
            self.assertLess(worst, 1e-4)
            total = sum(math.exp(a.logprob(w, (BOS,) * (order - 1))) for w in a.vocab() + [EOS])
            self.assertAlmostEqual(total, 1.0, places=4)

    def test_backoff_arithmetic(self):
        txt = "\\data\\\nngram 1=4\nngram 2=2\n\n\\1-grams:\n-1.0\t<unk>\n-99\t<s>\t-0.3\n-0.5\ta\t-0.2\n-0.7\tb\n\n" \
              "\\2-grams:\n-0.1\t<s>\ta\n-0.2\ta\tb\n\n\\end\\\n"
        with tempfile.NamedTemporaryFile("w", suffix=".arpa", delete=False, encoding="utf-8") as f:
            f.write(txt)
        lm, L = ArpaLM.load(f.name), math.log(10)
        self.assertAlmostEqual(lm.logprob("b", ("a",)), -0.2 * L)
        self.assertAlmostEqual(lm.logprob("b", ("<s>",)), (-0.3 - 0.7) * L)
        self.assertAlmostEqual(lm.logprob("zzz", ("a",)), (-0.2 - 1.0) * L)


class TestSegmenter(unittest.TestCase):
    def test_detects_utterance(self):
        sr, rng = 16000, np.random.RandomState(1)
        noise = lambda s: (rng.randn(int(s * sr)) * 0.001).astype(np.float32)
        speech = (0.2 * np.sin(2 * np.pi * 300 * np.arange(sr) / sr)).astype(np.float32)
        sig = np.concatenate([noise(1), speech, noise(1.5)])
        seg, ev = Segmenter(sr), []
        for i in range(0, len(sig), 1600):
            ev += [e for e, _ in seg.push(sig[i:i + 1600])]
        self.assertEqual((ev.count("start"), ev.count("end")), (1, 1))


if __name__ == "__main__":
    unittest.main()
