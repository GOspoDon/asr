import unittest
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from e09.analyze import alignment,paired_ci,load_run
from e09.groups import changes
from e09.profile import tags
from ruasr.evaluation.metrics import edit_ops


class GeneralDiagnostics(unittest.TestCase):
    def test_partial_run(self):
        with TemporaryDirectory() as tmp, patch("e09.analyze.ROOT",Path(tmp)):
            root = Path(tmp)
            (root/"tail.json").write_text('{"utterances":1,"wer":0,"cer":0,"decoder":{}}')
            (root/"tail.tsv").write_text("b\ty\ty\n")
            partial = root/"v2_v2.tsv"
            partial.write_text("a\tx\tz\n")
            refs = {"a":"x","b":"y"}
            self.assertEqual(load_run("v2_v2",refs)[1],{"a":"z","b":"y"})
            self.assertEqual(partial.read_text(),"a\tx\tz\n")
            for bad in ("b\ty\ty\n","a\twrong\tz\n",""):
                partial.write_text(bad)
                with self.assertRaises(ValueError):
                    load_run("v2_v2",refs)

    def test_alignment(self):
        sequences = [s for n in range(4) for s in product("ab",repeat=n)]
        for a,b in product(sequences, repeat=2):
            pairs = alignment(a,b)
            self.assertEqual(tuple(w for w,h in pairs if w is not None),a)
            self.assertEqual(tuple(h for w,h in pairs if h is not None),b)
            s = sum(w!=h and None not in (w,h) for w,h in pairs)
            self.assertEqual((s,sum(h is None for w,h in pairs),sum(w is None for w,h in pairs)),
                             edit_ops(a,b))

    def test_changes(self):
        self.assertEqual(changes(("o","n"),("a","n")),"reduction")
        self.assertEqual(changes(("e","n"),("o","n")),"yo")
        self.assertEqual(changes(("o","n"),("o","nj")),"soft")
        self.assertIsNone(changes(("o","n"),("a","nj")))
        self.assertIsNone(changes(("n",),("n","a")))

    def test_tags(self):
        self.assertIn("long_filtered",tags("он ждал пока за окном не закончится дождь".split()))
        self.assertNotIn("long_filtered",tags("один два три четыре пять шесть семь восемь".split()))
        self.assertTrue({"shopping","question"}<=tags("как купить билет".split()))

    def test_bootstrap(self):
        self.assertEqual(paired_ci([5,10],[-1,-2],100),[-.2,-.2])
