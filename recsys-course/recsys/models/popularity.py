"""Popularity baseline: recommend the items with the most training ratings.

This is the control group required by the assignment.  ``mode="count"`` ranks
by the number of ratings (the literal "most rated = most popular" rule);
``mode="bayes"`` ranks by a Bayesian-smoothed average rating, which is a common
stronger popularity variant and is useful as an extra sanity check.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..data import Split
from .base import Recommender


@dataclass
class PopularityConfig:
    mode: str = "count"          # "count" | "bayes"
    prior_count: float = 20.0    # only used by mode="bayes"


class Popularity(Recommender):
    name = "Pop"

    def __init__(self, config: PopularityConfig | None = None):
        self.cfg = config or PopularityConfig()
        self.item_scores_ = None
        self.item_counts_ = None

    def fit(self, split: Split, seed: int = 0, verbose: bool = False) -> "Popularity":
        counts = np.bincount(split.train.item, minlength=split.n_items).astype(np.float64)
        self.item_counts_ = counts
        if self.cfg.mode == "bayes":
            sums = np.bincount(split.train.item, weights=split.train.rating,
                              minlength=split.n_items)
            mu = float(split.train.rating.mean())
            m = self.cfg.prior_count
            self.item_scores_ = (sums + mu * m) / (counts + m)
        elif self.cfg.mode == "count":
            self.item_scores_ = counts.copy()
        else:
            raise ValueError(f"unknown popularity mode: {self.cfg.mode}")
        if verbose:
            top = np.argsort(-self.item_scores_)[:5]
            print(f"[Pop] top-5 items {top.tolist()} scores {self.item_scores_[top].round(2).tolist()}")
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        return np.tile(self.item_scores_.astype(np.float32), (len(users), 1))
