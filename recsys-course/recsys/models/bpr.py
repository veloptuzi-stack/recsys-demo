"""BPR -- Bayesian Personalised Ranking (chapter 3, compared method).

BPR learns user/item factors from *pairs* of observed and unobserved items:

    L = -sum_(u,i,j) log sigmoid(x_uij) + lambda/2 * ||Theta||^2,
    x_uij = p_u . q_i - p_u . q_j,      j ~ Uniform(unobserved items of u)

Only the relative order of items matters, so the score ``p_u . q_i`` is
dimension-free and can be used directly for top-N recommendation.  Training is
per-pair SGD with one (or ``neg_per_pos``) randomly sampled negative per
positive -- the standard BPR protocol.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..data import Split
from .base import Recommender


@dataclass
class BPRConfig:
    dim: int = 20
    lr: float = 0.05
    reg: float = 0.01
    epochs: int = 40
    neg_per_pos: int = 1
    init_std: float = 0.05
    positive_threshold: float = 0.0   # 0 = every rating is a positive (implicit view);
                                      # e.g. 5.0 = only 5-star ratings are positives


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + np.exp(-x))
    e = np.exp(x)
    return e / (1.0 + e)


class BPR(Recommender):
    name = "BPR"

    def __init__(self, config: BPRConfig | None = None):
        self.cfg = config or BPRConfig()
        self.U_ = None
        self.V_ = None
        self.loss_history_ = []
        self.n_users_ = 0
        self.n_items_ = 0

    def fit(self, split: Split, seed: int = 0, verbose: bool = False,
            epochs: int | None = None, on_epoch=None) -> "BPR":
        cfg = self.cfg
        rng = np.random.default_rng(seed)
        self.n_users_, self.n_items_ = split.n_users, split.n_items
        self.U_ = rng.normal(0.0, cfg.init_std, (split.n_users, cfg.dim))
        self.V_ = rng.normal(0.0, cfg.init_std, (split.n_items, cfg.dim))

        seen = np.zeros((split.n_users, split.n_items), dtype=bool)
        seen[split.train.user, split.train.item] = True

        if cfg.positive_threshold > 0:
            pos_mask = split.train.rating >= cfg.positive_threshold
        else:
            pos_mask = np.ones(len(split.train), dtype=bool)
        users = split.train.user[pos_mask]
        items = split.train.item[pos_mask]
        n = len(users)
        U, V = self.U_, self.V_
        n_items = self.n_items_
        lr, reg = cfg.lr, cfg.reg
        n_epochs = epochs or cfg.epochs
        for epoch in range(n_epochs):
            perm = rng.permutation(n)
            total = 0.0
            for idx in perm:
                u = users[idx]
                i = items[idx]
                p = U[u]
                q_i = V[i]
                for _ in range(cfg.neg_per_pos):
                    j = int(rng.integers(n_items))
                    tries = 0
                    while seen[u, j] and tries < 30:
                        j = int(rng.integers(n_items))
                        tries += 1
                    if seen[u, j]:
                        continue
                    q_j = V[j]
                    x = float(p @ (q_i - q_j))
                    # -log sigmoid(x) and its derivative
                    if x >= 0:
                        g = np.exp(-x) / (1.0 + np.exp(-x))
                    else:
                        g = 1.0 / (1.0 + np.exp(x))
                    total -= np.log(_sigmoid(x) + 1e-12)
                    p_old = p.copy()
                    p = p + lr * (g * (q_i - q_j) - reg * p)
                    V[i] = q_i + lr * (g * p_old - reg * q_i)
                    V[j] = q_j + lr * (-g * p_old - reg * q_j)
                    U[u] = p
                    q_i = V[i]
            self.loss_history_.append(total / max(n, 1))
            if verbose and (epoch + 1) % 10 == 0:
                print(f"[BPR] epoch {epoch + 1}/{n_epochs} mean loss {total / max(n, 1):.4f}")
            if on_epoch is not None:
                if on_epoch(epoch + 1, self) is False:
                    break
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        users = np.asarray(users, dtype=np.int64)
        return (self.U_[users] @ self.V_.T).astype(np.float32)
