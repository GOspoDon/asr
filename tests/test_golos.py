import io
import json
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
    import soundfile
except ImportError:
    pa = None


def example(value, text="мама"):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setparams((1, 2, 16000, 0, "NONE", ""))
        w.writeframes(np.full(8000, value, "<i2").tobytes())
    return {"audio": {"bytes": buf.getvalue(), "path": None}, "transcription": text}


@unittest.skipIf(pa is None, "optional Golos dependencies")
class Golos(unittest.TestCase):
    def test_keep_flac(self):
        from scripts.prepare_golos import decode
        buf = io.BytesIO()
        soundfile.write(buf, np.zeros(16000), 16000, format="FLAC")
        seconds, _, ext = decode(buf.getvalue())
        self.assertEqual((seconds, ext), (1.0, ".flac"))

    def test_prepare_twice(self):
        from scripts.prepare_golos import prepare
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "src"
            source.mkdir()
            rows = {"train": [example(1), example(1), example(2, "12"),
                              {"audio": {"bytes": b"broken"}, "transcription": "тест"}],
                    "validation": [example(3)], "test": [example(4)]}
            for split, data in rows.items():
                pq.write_table(pa.Table.from_pylist(data), source / f"{split}-00000-of-00001.parquet")
            prepare(source, root)
            wav = Path((root / "train/wav.scp").read_text(encoding="utf8").strip().split(" ", 1)[1])
            stamp = wav.stat().st_mtime_ns
            prepare(source, root)
            self.assertEqual(stamp, wav.stat().st_mtime_ns)
            self.assertEqual(wav.read_bytes(), example(1)["audio"]["bytes"])
            self.assertEqual(len(list(root.rglob("*.wav"))), 3)
            self.assertFalse(list(root.rglob("utt2spk")))
            self.assertEqual((root / "train/text").read_bytes(), (root / "smoke/text").read_bytes())
            stats = json.loads((root / "golos_manifest.json").read_text(encoding="utf8"))
            self.assertEqual(stats["reasons"], dict(duplicate_audio=1, invalid_transcription=1,
                                                   unreadable_audio=1))
            self.assertEqual(stats["splits"]["dev"]["records"], 1)
            (source / "test-00000-of-00001.parquet").rename(source / "test-00000-of-00002.parquet")
            with self.assertRaises(ValueError):
                prepare(source, root)
