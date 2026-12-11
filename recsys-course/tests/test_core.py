"""Unit tests: split integrity, metric correctness, model sanity, CCR gradients."""

from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from recsys.data import (Interactions, Split, _prepare, leave_last_relevant_out,
                         leave_one_out, load_movielens)
from recsys.metrics import evaluate_ranking
from recsys.models import BPR, BPRConfig, CCR, CCRConfig, PMF, PMFConfig, Popularity


class DummyModel:
    """Returns a pre-computed score matrix (used to verify the metrics)."""

    def __init__(self, matrix, name="dummy"):
        self.matrix = matrix
        self.name = name

    def score(self, users):
        return self.matrix[users]


def tiny_dataset() -> "object":
    rows = []
    for u in range(20):
        for k in range(5):
            i = (u * 3 + k * 7) % 30
            rows.append((u, i, 1 + (u + k) % 5, 1000 + u * 10 + k))
    df = pd.DataFrame(rows, columns=["user", "item", "rating", "timestamp"])
    return _prepare(df, "tiny", min_user=3, min_item=1)


class TestSplits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = load_movielens(Path(__file__).resolve().parents[1] / "data" / "ml-100k")

    def test_leave_one_out(self):
        split = leave_one_out(self.ds)
        per_user_test = np.bincount(split.test.user, minlength=self.ds.n_users)
        per_user_val = np.bincount(split.val.user, minlength=self.ds.n_users)
        self.assertTrue(np.all(per_user_test == 1))
        self.assertTrue(np.all(per_user_val == 1))
        # train / val / test are disjoint
        train_pairs = set(zip(split.train.user, split.train.item))
        for arr in (split.val, split.test):
            for u, i in zip(arr.user, arr.item):
                self.assertNotIn((u, i), train_pairs)

    def test_relevant_split(self):
        split = leave_last_relevant_out(self.ds, threshold=5.0)
        self.assertTrue(np.all(split.test.rating == 5.0))
        self.assertTrue(np.all(split.val.rating == 5.0))
        self.assertGreater(len(split.test), 800)
        # the test item is the user's chronologically last 5-star rating
        df = self.ds.df
        for u, i in zip(split.test.user[:50], split.test.item[:50]):
            fives = df[(df.u == u) & (df.r == 5.0)].sort_values(["t", "i"])
            self.assertEqual(int(fives.iloc[-1]["i"]), int(i))


class TestMetrics(unittest.TestCase):
    def _split(self):
        train = Interactions(np.array([0, 0, 1]), np.array([0, 1, 0]),
                             np.array([5.0, 4.0, 3.0]))
        val = Interactions(np.array([0]), np.array([4]), np.array([4.0]))
        test = Interactions(np.array([0, 1]), np.array([2, 2]), np.array([5.0, 5.0]))
        return Split("toy", train, val, test, 2, 5,
                     np.array([0, 1]), np.array([0, 1, 2, 3, 4]))

    def test_perfect_ranking(self):
        split = self._split()
        matrix = np.array([[0.0, 0.0, 9.0, 0.0, 0.0], [0.0, 0.0, 9.0, 0.0, 0.0]])
        res = evaluate_ranking(DummyModel(matrix), split, ks=(1,))
        self.assertAlmostEqual(res.metrics["NDCG@1"], 1.0)
        self.assertAlmostEqual(res.metrics["Precision@1"], 1.0)
        self.assertAlmostEqual(res.metrics["Recall@1"], 1.0)
        self.assertAlmostEqual(res.metrics["1-call@1"], 1.0)

    def test_masked_items_are_not_recommended(self):
        split = self._split()
        matrix = np.array([[9.0, 9.0, 1.0, 0.0, 9.0], [9.0, 0.0, 1.0, 0.0, 0.0]])
        res = evaluate_ranking(DummyModel(matrix), split, ks=(1,))
        # train/val items are masked, so only item 2 is a candidate -> perfect
        self.assertAlmostEqual(res.metrics["NDCG@1"], 1.0)

    def test_ndcg_position(self):
        split = self._split()
        matrix = np.array([[0.0, 0.0, 5.0, 9.0, 0.0], [0.0, 0.0, 9.0, 0.0, 0.0]])
        res = evaluate_ranking(DummyModel(matrix), split, ks=(2,))
        # user 0 sees item 2 at rank 2 -> DCG = 1/log2(3); user 1 at rank 1
        self.assertAlmostEqual(res.metrics["NDCG@2"], (1 / np.log2(3) + 1.0) / 2.0)


class TestModels(unittest.TestCase):
    def test_popularity_top_item(self):
        ds = tiny_dataset()
        split = leave_one_out(ds)
        counts = np.bincount(split.train.item, minlength=ds.n_items)
        pop = Popularity().fit(split)
        self.assertEqual(int(np.argmax(pop.score(np.array([0]))[0])), int(np.argmax(counts)))

    def test_pmf_rating_accuracy(self):
        ds = tiny_dataset()
        split = leave_one_out(ds)
        pmf = PMF(PMFConfig(solver="als", dim=5, als_iters=8, als_reg=0.1)).fit(split)
        pred = pmf.predict(split.test.user, split.test.item)
        rmse = float(np.sqrt(np.mean((pred - split.test.rating) ** 2)))
        self.assertLess(rmse, 2.0)
        self.assertTrue(np.all(pred >= 1.0) and np.all(pred <= 5.0))

    def test_every_model_scores_finite(self):
        ds = tiny_dataset()
        split = leave_one_out(ds)
        models = [
            Popularity(),
            PMF(PMFConfig(solver="als", dim=4, als_iters=3)),
            BPR(BPRConfig(dim=4, epochs=2)),
            CCR(CCRConfig(dim=4, epochs=2)),
        ]
        users = np.arange(5)
        for model in models:
            model.fit(split, seed=0)
            scores = model.score(users)
            self.assertEqual(scores.shape, (5, ds.n_items))
            self.assertTrue(np.isfinite(scores).all(), model.name)


class TestCCRGradients(unittest.TestCase):
    """Finite-difference check of one CCR user mini-batch (including the context)."""

    def test_gradient_matches_finite_difference(self):
        u = 0
        train = Interactions(
            np.array([0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2]),
            np.array([0, 1, 2, 3, 0, 4, 5, 1, 2, 3, 5]),
            np.array([5.0, 4.0, 3.0, 2.0, 4.0, 5.0, 3.0, 2.0, 5.0, 4.0, 2.0]),
        )
        empty = Interactions(np.empty(0, int), np.empty(0, int), np.empty(0))
        split = Split("grad", train, empty, empty, 3, 6,
                      np.arange(3), np.arange(6))
        model = CCR(CCRConfig(dim=3, lr=1.0, reg=0.0, epochs=1, rho=1, init_std=0.1))
        ui, seen, rng = model._init(split, seed=0)
        fixed_neg = np.array([4, 5], dtype=np.int64)

        def with_fixed(m):
            m._sample_negatives = lambda *a, **kw: fixed_neg.copy()
            return m

        base = with_fixed(copy.deepcopy(model))
        updated = with_fixed(copy.deepcopy(model))
        updated._train_user(u, ui, seen, rng)
        delta = {k: base.__dict__[k] - updated.__dict__[k]
                 for k in ("bu_", "bi_", "U_", "V_", "M_")}

        eps = 1e-6

        def loss_of(mod):
            m = with_fixed(copy.deepcopy(mod))
            return m._train_user(u, ui, seen, rng)

        def numeric(idx, arr_name):
            plus = copy.deepcopy(base)
            minus = copy.deepcopy(base)
            arr_p = plus.__dict__[arr_name]
            arr_m = minus.__dict__[arr_name]
            arr_p[idx] += eps
            arr_m[idx] -= eps
            return (loss_of(plus) - loss_of(minus)) / (2 * eps)

        checks = [
            ("bu_", (u,)),
            ("bi_", (0,)),
            ("U_", (u, 0)),
            ("V_", (0, 0)),
            ("M_", (3, 0, 0)),
            ("M_", (1, 2, 1)),
        ]
        for name, idx in checks:
            analytic = delta[name][idx]  # update = -lr * grad, lr = 1 -> delta = grad
            numeric_grad = numeric(idx, name)
            self.assertAlmostEqual(
                float(analytic), float(numeric_grad), places=5,
                msg=f"{name}{idx}: analytic {analytic:.6f} vs numeric {numeric_grad:.6f}",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
