from pathlib import Path
import tempfile
import unittest
import numpy as np
from ruasr.audio.io import load_audio
from ruasr.data.kaldi import load_data_dir, read_kv
from .live import Endpoint, timed
from .record import accept
from .report import summarize


class CaptureTests(unittest.TestCase):
    def test_ready_after_samples(self):
        seen, ready = [], []
        x = np.arange(24000, dtype=np.float32)

        def source():
            try:
                for i in range(0, len(x), 800):
                    seen.append(i)
                    yield x[i:i+800]
            finally:
                seen.append("closed")

        stream = timed(source(), 16000, .75, 400, lambda n: ready.append((n, len(seen))))
        self.assertFalse(ready)
        np.testing.assert_array_equal(np.concatenate(list(stream)), x[:18400])
        self.assertEqual(ready, [(6400, 8)])
        self.assertEqual(seen[-1], "closed")

    def test_preroll_two_segments_and_partial_tail(self):
        # 20 ms frames, speech at frames 35 and 96. Second phrase ends mid-frame.
        x = np.random.default_rng(42).normal(0, 1e-6, 116*320+73).astype("f4")
        x[35*320:46*320] += .2
        x[96*320:] += .3
        for pre in (300, 400, 500):
            for block in (17, 320, 1600, 4111, len(x)):
                vad = Endpoint(16000, pre, .8, 30)
                events = []
                for i in range(0, len(x), block):
                    events.extend(vad.push(x[i:i+block]))
                events.extend(vad.flush())
                self.assertEqual(vad.flush(), [])
                self.assertEqual(vad.starts, [(35-pre//20)*320, 86*320])
                actual = np.concatenate([s for kind, s in events if kind != "end"])
                # Only ten quiet frames remain after endpoint; second pre-roll cannot reuse them twice.
                expected = x[vad.starts[0]:]
                np.testing.assert_array_equal(actual, expected)

    def test_rerecord(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for value in (.1, .2):
                x = np.full(1200, value, dtype="f4")
                accept(root, "a", "дом", "speaker", x, {})
                rows = load_data_dir(root, need_text=True)
                self.assertEqual(len(rows), 1)
                np.testing.assert_array_equal(load_audio(rows[0].wav), x)
            self.assertEqual(len(list((root/"wav").glob("*.wav"))), 2)
            self.assertEqual(read_kv(root/"utt2spk"), {"a": "speaker"})

    def test_counts(self):
        stats = summarize([dict(text="а б", hypothesis="а а б", oov=["б"],
                                S=0, I=2, D=0, N=4)])
        self.assertEqual(stats["word_ops"], dict(S=0, D=0, I=1))
        self.assertEqual(stats["PER"], .5)
        self.assertEqual(stats["OOV"], .5)
