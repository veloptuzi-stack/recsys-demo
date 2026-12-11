"""PMF -- probabilistic matrix factorisation with user/item biases (chapter 2).

Prediction rule (course slide 2.3 / ch3 eq. 1)::

    r_hat(u, i) = mu + b_u + b_i + P_u . Q_i

The model is trained by minimising the regularised squared error

    L = sum_(u,i) (r_ui - r_hat_ui)^2 + lambda * (||P||^2 + ||Q||^2 + b_u^2 + b_i^2)

Two solvers are provided, both covered in the course:

* ``als``  -- alternating least squares; each half-step is a ridge regression
  with the closed-form solution ``theta = (X^T X + lambda I)^-1 X^T y``.
* ``sgd``  -- user-wise mini-batch stochastic gradient descent.

For top-N ranking the predicted rating itself is used as the score, exactly
like the ``PMF`` baseline in the CCR paper.  This is intentionally the
"regression loss used for ranking" reference point: it shows why squared loss is
a poor proxy for ranking.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..data import Split, UserIndex
from .base import Recommender


@dataclass
class PMFConfig:
    dim: int = 20
    solver: str = "als"          # "als" | "sgd"
    lr: float = 0.05             # sgd only
    epochs: int = 40             # sgd only
    reg: float = 0.05            # sgd L2
    als_reg: float = 0.08        # als L2
    als_iters: int = 12
    init_std: float = 0.01
    clip: float = 5.0            # clip predicted ratings into the rating range


class PMF(Recommender):
    name = "PMF"

    def __init__(self, config: PMFConfig | None = None):
        self.cfg = config or PMFConfig()
        self.mu_ = 0.0
        self.bu_ = None
        self.bi_ = None
        self.P_ = None
        self.Q_ = None
        self.train_loss_ = []
        self.n_users_ = 0
        self.n_items_ = 0

    # ------------------------------------------------------------------ #
    def fit(self, split: Split, seed: int = 0, verbose: bool = False) -> "PMF":
        cfg = self.cfg
        rng = np.random.default_rng(seed)
        ui = UserIndex(split.train, split.n_users)
        self.n_users_, self.n_items_ = split.n_users, split.n_items
        self.mu_ = float(split.train.rating.mean())
        self.lo_ = float(split.train.rating.min())
        self.hi_ = float(split.train.rating.max())
        self.bu_ = np.zeros(split.n_users)
        self.bi_ = np.zeros(split.n_items)
        self.P_ = rng.normal(0.0, cfg.init_std, (split.n_users, cfg.dim))
        self.Q_ = rng.normal(0.0, cfg.init_std, (split.n_items, cfg.dim))

        if cfg.solver == "als":
            self._fit_als(ui, verbose)
        elif cfg.solver == "sgd":
            self._fit_sgd(ui, rng, verbose)
        else:
            raise ValueError(f"unknown solver: {cfg.solver}")
        return self

    # ------------------------------------------------------------------ #
    def _fit_als(self, ui: UserIndex, verbose: bool) -> None:
        cfg = self.cfg
        reg = cfg.als_reg
        eye = np.eye(cfg.dim + 1)
        for it in range(cfg.als_iters):
            # ---- user half-step: solve [b_u, P_u] against residual r - mu - b_i
            for u in range(self.n_users_):
                items = ui.items_of(u)
                if len(items) == 0:
                    continue
                x = self.Q_[items]
                design = np.empty((len(items), cfg.dim + 1))
                design[:, 0] = 1.0
                design[:, 1:] = x
                y = ui.ratings_of(u) - self.mu_ - self.bi_[items]
                a = design.T @ design + reg * eye
                theta = np.linalg.solve(a, design.T @ y)
                self.bu_[u] = theta[0]
                self.P_[u] = theta[1:]
            # ---- item half-step: solve [b_i, Q_i] against r - mu - b_u
            order = np.argsort(ui.item, kind="stable")
            item_sorted = ui.item[order]
            user_sorted = ui.user[order]
            rating_sorted = ui.rating[order]
            starts = np.searchsorted(item_sorted, np.arange(self.n_items_), side="left")
            ends = np.searchsorted(item_sorted, np.arange(self.n_items_), side="right")
            for i in range(self.n_items_):
                lo, hi = starts[i], ends[i]
                if lo == hi:
                    continue
                users = user_sorted[lo:hi]
                design = np.empty((hi - lo, cfg.dim + 1))
                design[:, 0] = 1.0
                design[:, 1:] = self.P_[users]
                y = rating_sorted[lo:hi] - self.mu_ - self.bu_[users]
                a = design.T @ design + reg * eye
                theta = np.linalg.solve(a, design.T @ y)
                self.bi_[i] = theta[0]
                self.Q_[i] = theta[1:]
            if verbose:
                print(f"[PMF-ALS] iter {it + 1}/{cfg.als_iters}")

    # ------------------------------------------------------------------ #
    def _fit_sgd(self, ui: UserIndex, rng: np.random.Generator, verbose: bool) -> None:
        cfg = self.cfg
        users = np.flatnonzero(ui.has_items)
        for epoch in range(cfg.epochs):
            total = 0.0
            for u in rng.permutation(users):
                items = ui.items_of(u)
                r = ui.ratings_of(u)
                p_u = self.P_[u]
                pred = self.mu_ + self.bu_[u] + self.bi_[items] + p_u @ self.Q_[items].T
                err = r - pred
                total += float(err @ err)
                n = len(items)
                self.bi_[items] += cfg.lr * (err - cfg.reg * self.bi_[items])
                self.Q_[items] += cfg.lr * (err[:, None] * p_u - cfg.reg * self.Q_[items])
                self.bu_[u] += cfg.lr * (float(err.mean()) - cfg.reg * self.bu_[u])
                self.P_[u] += cfg.lr * (
                    (err[:, None] * self.Q_[items]).mean(axis=0) - cfg.reg * p_u
                )
            self.train_loss_.append(total)
            if verbose and (epoch + 1) % 10 == 0:
                print(f"[PMF-SGD] epoch {epoch + 1}/{cfg.epochs} train SSE {total:.1f}")

    # ------------------------------------------------------------------ #
    def predict(self, users: np.ndarray, items: np.ndarray) -> np.ndarray:
        pred = (self.mu_ + self.bu_[users] + self.bi_[items]
                + np.sum(self.P_[users] * self.Q_[items], axis=1))
        return np.clip(pred, self.lo_, self.hi_)

    def score(self, users: np.ndarray) -> np.ndarray:
        users = np.asarray(users, dtype=np.int64)
        s = (self.mu_ + self.bu_[users][:, None] + self.bi_[None, :]
             + self.P_[users] @ self.Q_.T)
        return s.astype(np.float32)
