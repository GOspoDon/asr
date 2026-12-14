import unittest

from e12.corpus import split
from e12.run import config
from ruasr.phonetics.g2p import all_phones


class Night(unittest.TestCase):
    def test_schedule(self):
        cfg = config(False)
        self.assertEqual(len(all_phones()), 43)
        self.assertEqual(cfg["mono"]["mixtures"], [1,2,4,8,16])
        self.assertEqual(cfg["tri"]["mixtures"], [1,2,4,8])
        self.assertEqual((cfg["tri"]["max_leaves"],cfg["tri"]["min_child"]), (2000,1000))
        self.assertEqual((cfg["jobs"],cfg["blas_threads"],cfg["seed"]), (8,1,42))
        self.assertEqual(cfg["algorithm"],"baum-welch")
        self.assertNotEqual(cfg["source_mono"], config(True)["source_mono"])

    def test_folds(self):
        rows = [dict(id=str(i), speaker=str(i//10) if i<300 else "",
                     pcm=str(i%370),key=str(i%330)) for i in range(400)]
        folds = split(rows)
        self.assertEqual(folds,split(rows[::-1]))
        for field in ("speaker","key","pcm"):
            seen = set()
            for name,part in folds.items():
                self.assertTrue(part)
                values = {r[field] for r in part}
                if name != "train":
                    self.assertNotIn("",values)
                self.assertTrue(seen.isdisjoint(values))
                seen.update(values)

    def test_repeated_prompts(self):
        rows = [dict(id=str(i), speaker=str(i//81), pcm=str(i), key=str(i%81))
                for i in range(81*20)]
        folds = split(rows)
        self.assertEqual(len(folds["train"]), 73*10)
        for ds in ["dev","test"]:
            self.assertEqual(len(folds[ds]),20)
            self.assertEqual(len({r["key"] for r in folds[ds]}),4)
