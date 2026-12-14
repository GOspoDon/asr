import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest

import numpy as np

from scripts.recipe import recipe
from scripts.prepare_golos_full import prepare, subsets
from ruasr.audio.io import load_audio
from ruasr.data.kaldi import load_data_dir
from ruasr.storage.alignment import read_alignment, reference

try:
    import soundfile as sf
except ImportError:
    sf = None


class TestE04(unittest.TestCase):
    def test_schedules(self):
        for name in ("smoke", "Golos100", "Golos300", "GolosFull"):
            cfg = recipe("configs/" + name + ".json")
            self.assertEqual(cfg["mono"]["experiment"], cfg["source_mono"])
        cfg = recipe("configs/Golos100.json")
        self.assertEqual([6, 4, 4, 4, 4], cfg["mono"]["iterations"])
        self.assertEqual(3000, cfg["tri"]["max_leaves"])
        self.assertEqual(recipe("smoke", True), recipe("E00"))
        self.assertEqual(recipe("E02", True), recipe("E01"))
        self.assertEqual("models/tri_v1", recipe("E02", True)["tri"]["model"])
        with tempfile.TemporaryDirectory() as d:
            config = Path(d) / "broken.json"
            cfg["mono"]["iterations"].pop()
            config.write_text(json.dumps(cfg))
            with self.assertRaises(ValueError):
                recipe(config)

    def test_resume_alignment_shard(self):
        from types import SimpleNamespace
        from ruasr.storage.experiment import Experiment
        from ruasr.storage.triphone import alignment_index
        from ruasr.storage.alignment import _mapped
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            folder = root / "alignments"
            a = np.arange(32, dtype=np.int32).reshape(-1, 4)
            run = SimpleNamespace(root=root)
            Experiment.alignments(run, [("a", a[:2]), ("b", a[2:])])
            def fail_if_read():
                raise AssertionError("resume should reuse published index")
                yield
            Experiment.alignments(run, fail_if_read())
            refs = {"a": SimpleNamespace(frames=2), "b": SimpleNamespace(frames=6)}
            rows = [SimpleNamespace(id=k) for k in refs]
            paths, _ = alignment_index(folder, rows, refs)
            self.assertEqual(len(list(folder.glob("*.npy"))), 1)
            try:
                np.testing.assert_array_equal(read_alignment(paths["b"]), a[2:])
            finally:
                _mapped.cache_clear()

    def test_nested(self):
        rows = [(i, 0, 0, 1, "", i % 2, i % 5) for i in range(100)]
        targets = {"a": 10, "b": 30, "c": 50}
        a, b, c = dict(subsets(rows, 42, targets)).values()
        self.assertEqual(c[:30], b)
        self.assertEqual(b[:10], a)
        self.assertEqual(5, len({r[-1] for r in a}))
        self.assertEqual(c, dict(subsets(rows, 42, targets))["c"])
        self.assertNotEqual(c, dict(subsets(rows, 43, targets))["c"])

    def test_old_alignment(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            a = np.arange(32, dtype=np.int32).reshape(-1, 4)
            np.save(folder / "old.npy", a)
            np.testing.assert_array_equal(read_alignment(reference(folder, "old.npy", 8)), a)
            with self.assertRaises(ValueError):
                reference(folder, "../bad.npy@0", 1)

    @unittest.skipUnless(sf and "OPUS" in sf.available_subtypes("OGG"), "requires libsndfile Opus")
    def test_archive(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            dev, out = root / "dev", root / "out"
            dev.mkdir()
            t = np.arange(16000) / 16000
            sf.write(dev / "d.wav", np.sin(2*np.pi*400*t), 16000)
            (dev / "wav.scp").write_text(f"d {dev / 'd.wav'}\n")
            (dev / "text").write_text("d привет\n", encoding="utf8")

            def put(name, data):
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))

            with tarfile.open(root / "golos.tar", "w") as tar:
                k = 0
                train_manifest = []
                for split in ("test", "train"):
                    for kind in ("crowd", "farfield"):
                        prefix = f"{split}_opus/{kind}/"
                        manifest = []
                        for _ in range(5):
                            k += 1
                            buf = io.BytesIO()
                            freq = 400 if k == 12 else 510 if k == 13 else 500 + k*10
                            sf.write(buf, np.sin(2*np.pi*freq*t), 16000, format="OGG", subtype="OPUS")
                            rel = f"files/{k}.opus"
                            put(prefix + rel, buf.getvalue())
                            if split == "train":
                                rel = kind + "/" + rel
                            row = dict(id=str(k), text="привет" if k == 11 else "тест",
                                       duration=3 if k == 14 else 1, audio_filepath=rel)
                            if k == 15:
                                row["audio_filepath"] = "../15.opus"
                            if k == 16:
                                row["speaker_id"] = "real"
                            manifest.append(json.dumps(row))
                        if split == "train":
                            train_manifest.extend(manifest)
                        else:
                            put(prefix + "manifest.jsonl", "\n".join(manifest).encode())
                put("train_opus/manifest.jsonl", "\n".join(train_manifest).encode())
            args = root, out, dev, 42, 1, {"smoke": 1, "100": 2, "300": 3}
            info = prepare(*args)
            self.assertEqual(info, prepare(*args, verify=True))
            for reason in ("dev_text", "dev_audio", "duplicate_audio", "invalid_path", "duration_mismatch"):
                self.assertEqual(info["exclusions"][reason], 1)
            rows = load_data_dir(out / "train")
            self.assertEqual(len(rows), 5)
            from ruasr.audio.archive import close_archive
            try:
                self.assertEqual(len(load_audio(rows[0].wav)), 16000)
            finally:
                close_archive()
            self.assertTrue({r.id for r in rows}.isdisjoint(r.id for r in load_data_dir(out / "test")))
            self.assertEqual((out / "train/utt2spk").read_text().strip(), "16 real")
            (out / "100/text").write_text("")
            with self.assertRaises(ValueError):
                prepare(*args, verify=True)
