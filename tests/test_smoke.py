"""Small deterministic WAV -> model -> streaming regression."""
import json
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from pathlib import Path

from tools.make_toy_corpus import make_toy_corpus
from ruasr.audio.io import read_wav
from ruasr.audio.sources import MicrophoneSource
from ruasr.cli.main import main
from ruasr.runtime.model import ASRModel


class Smoke(unittest.TestCase):
    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_toy_corpus(tmp, 8, 1, 100, seed=7)
            train, feats, lex, lm, model = [
                str(root / name) for name in ("train", "feats", "lex.txt", "lm.arpa.gz", "model")]
            main(["features", "--data", train, "--out", feats, "--jobs", "1"])
            main(["lexicon", "--data", train, "--out", lex])
            main(["lm", "--data", train, "--text", str(root / "lm_text.txt"), "--out", lm])
            run = root / "experiment"
            main(["train", "--experiment", str(run), "--data", train, "--feats", feats, "--lexicon", lex,
                  "--out", model, "--mixtures", "1", "--iters", "1", "--jobs", "1",
                  "--algorithm", "baum-welch"])
            self.assertTrue((run / "checkpoints/00001/acoustic.npz").exists())
            frames = json.loads((run / "training.jsonl").read_text())["frames"]
            self.assertEqual(frames, sum(len(np.load(p)) for p in (run / "alignments").glob("*.npy")))
            from scripts.train_tri import inputs
            decode = root / "decode.txt"
            decode.write_bytes(Path(lex).read_bytes() + b"\n")
            main(["pack", "--model", model, "--lexicon", str(decode), "--lm", lm])
            inputs(run, Path(model), Path(train), Path(feats), Path(lex))
            with self.assertRaisesRegex(ValueError, "incompatible monophone"):
                inputs(run, Path(model), Path(train), Path(feats), decode)
            wav = str(root / "wav/dev_00000.wav")
            main(["recognize", "--model", model, "--max-active", "768", "--max-histories", "4", "--max-word-ends", "40", wav])
            main(["evaluate", "--model", model, "--data", str(root / "dev"),
                  "--metrics", str(run / "metrics.json")])
            self.assertIn("wer", json.loads((run / "metrics.json").read_text()))
            samples, sr = read_wav(wav)
            self.assertEqual(sr, 16000)
            main(["tune", "--model", model, "--data", str(root / "dev"), "--beam", "250",
                  "--lm-scale", "10", "--word-penalty", "0", "--save"])
            loaded = ASRModel.load(model)
            self.assertEqual(loaded.decoder_cfg.beam, 250)
            results, scores = [], []
            for block in (len(samples), 777):
                rec = loaded.recognizer()
                for i in range(0, len(samples), block):
                    rec.accept_waveform(samples[i:i + block])
                    rec.partial()
                result = rec.finalize()
                results.append(result.text)
                scores.append((result.score, result.words))
            self.assertTrue(results[0])
            self.assertEqual(*results)
            self.assertEqual(*scores)
            with patch("ruasr.audio.sources._import_sounddevice") as backend:
                sd = backend.return_value
                sd.query_devices.return_value = dict(name="test", default_samplerate=16000)
                mic = MicrophoneSource()
                callback = sd.InputStream.call_args.kwargs["callback"]
                blocks = iter(mic)
                rec = loaded.recognizer()
                for i in range(0, len(samples), 1600):
                    block = samples[i:i + 1600, None]
                    callback(block, len(block), None, None)
                    rec.accept_waveform(next(blocks))
                blocks.close()
                self.assertEqual(rec.finalize().text, results[0])
                sd.InputStream.return_value.close.assert_called_once()
