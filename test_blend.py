import unittest

import numpy as np
from sklearn.metrics import roc_auc_score

from blend import ROOT, midpoint, replay, stages


class Regression(unittest.TestCase):
    def test_ties(self):
        np.testing.assert_allclose(midpoint([1, 1, 3]), [1/3, 1/3, 5/6])

    def test_archive(self):
        replay()

    def test_oof(self):
        expected = dict(local=.9463344692, extended=.9465813403, anchor=.9466005804,
                        linear=.9466072421, transfer=.9466013080)
        with np.load(ROOT / "ranks/oof.npz") as data:
            self.assertEqual(len(data["id"]), 668665)
            self.assertEqual(set(dict(stages(data))), set(expected))
        if (ROOT / "data/train.csv").exists():
            import pandas as pd
            y = pd.read_csv(ROOT / "data/train.csv").set_index("id").Will_Buy_EV
            with np.load(ROOT / "ranks/oof.npz") as data:
                for name, scores in stages(data):
                    self.assertAlmostEqual(roc_auc_score(y.loc[data["id"]].eq("Yes"), scores),
                                           expected[name], places=9)
