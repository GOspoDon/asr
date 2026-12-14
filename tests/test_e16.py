import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

from e16 import prepare, report


class TestE16(unittest.TestCase):
    def test_blind(self):
        with tempfile.TemporaryDirectory() as d, patch.object(prepare, "ROOT", Path(d)):
            prepare.stage("clip0001", np.zeros(1600), "слово")
            wav = Path(d, "blind", "clip0001.wav")
            self.assertEqual(list(wav.parent.iterdir()), [wav])
            self.assertEqual(wav.read_bytes(), Path(d, "align", wav.name).read_bytes())
            with self.assertRaises(ValueError):
                prepare.stage("../bad", [], "")

    def test_version(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d, "test.zip")
            for version, complete in [("1.0.0", True), ("3.1.0", False), ("3.1.0", True)]:
                with zipfile.ZipFile(path, "w") as z:
                    z.writestr("ru/meta.json", json.dumps(dict(version=version)))
                    if complete:
                        for f in ("tree", "final.mdl", "phones.txt"):
                            z.writestr("ru/" + f, "fixture")
                if complete and version == "3.1.0":
                    self.assertEqual(prepare.verify(path)["version"], version)
                else:
                    with self.assertRaises(ValueError):
                        prepare.verify(path)

    def test_intervals(self):
        grid = '''item [1]:
        name = "phones"
        intervals [1]:
            xmin = 0
            xmax = 0.1
            text = ""
        intervals [2]:
            xmin = 0.1
            xmax = 0.2
            text = "ʂ"'''
        self.assertEqual(list(report.intervals(grid)),
                         [("phones", 0, .1, ""), ("phones", .1, .2, "ʂ")])

    def test_missing_is_deletion(self):
        out = report.metrics([dict(key="a", ref="два слова")], {}, {"два"})
        self.assertEqual((out["D"], out["missing"], out["unknown"], out["wer"]),
                         (2, 1, 1, 100))
