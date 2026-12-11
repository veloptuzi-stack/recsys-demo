r"""CCR -- Context-aware Collaborative Ranking (chapter 3, the course model).

Prediction rule (slides eq. 5-6)::

    r_hat(u, i) = mu + b_u + b_i + (U_u + C_u)^T V_i
    C_u = sum_r  1 / sqrt(|I_u^r \ {i}|) * sum_{i' in I_u^r \ {i}} M^r_{i'}

``C_u`` is the user's *inherent preference context*: the items the user has
already rated, grouped by rating value, each group represented by the mean of
its rating-conditioned embedding ``M^r``.  Because the target item ``i`` is
excluded from the context sum, the context is a genuine function of the
candidate item -- unlike a plain user bias.

Samples (slides 10-11):

* positives:   observed ratings ``r_ui >= mean_u``  (y = +1)
* negatives:   observed ratings ``r_ui <  mean_u``  (y = -1)
* plus ``rho * |R|`` uniformly sampled unobserved pairs (y = -1)

Training minimises the logistic loss ``-log sigmoid(y * r_hat)`` plus L2.
The implementation uses user-wise mini-batch SGD: all samples of one user are
scored together with NumPy, gradients are accumulated, and the context-embedding
gradient is aggregated in closed form.  This is mathematically the same update
as per-sample SGD (up to the mini-batch averaging factor), but fast enough to
train on MovieLens in seconds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..data import Split, UserIndex
from .base import Recommender


@dataclass
class CCRConfig:
    dim: int = 20
    lr: float = 0.05
    reg: float = 0.005
    epochs: int = 20
    rho: int = 3
    init_std: float = 0.05
    use_context: bool = True   # ablation switch: False -> pointwise logistic MF


class CCR(Recommender):
    name = "CCR"

    def __init__(self, config: CCRConfig | None = None):
        self.cfg = config or CCRConfig()
        self.mu_ = 0.0
        self.bu_ = None
        self.bi_ = None
        self.U_ = None
        self.V_ = None
        self.M_ = None           # (n_levels, n_items, dim)
        self.levels_ = None
        self.level_map_ = {}
        self.C_ = None           # cached context per user (for scoring)
        self.loss_history_ = []
        self.n_users_ = 0
        self.n_items_ = 0

    # ------------------------------------------------------------------ #
    def _init(self, split: Split, seed: int):
        cfg = self.cfg
        rng = np.random.default_rng(seed)
        ui = UserIndex(split.train, split.n_users)
        self.n_users_, self.n_items_ = split.n_users, split.n_items
        self.mu_ = float(split.train.rating.mean())
        self.levels_ = np.unique(split.train.rating)
        self.level_map_ = {float(v): k for k, v in enumerate(self.levels_)}
        n_levels = len(self.levels_)
        self.bu_ = np.zeros(split.n_users)
        self.bi_ = np.zeros(split.n_items)
        self.U_ = rng.normal(0.0, cfg.init_std, (split.n_users, cfg.dim))
        self.V_ = rng.normal(0.0, cfg.init_std, (split.n_items, cfg.dim))
        self.M_ = rng.normal(0.0, cfg.init_std, (n_levels, split.n_items, cfg.dim))
        if not cfg.use_context:
            self.M_[:] = 0.0
        seen = np.zeros((split.n_users, split.n_items), dtype=bool)
        seen[split.train.user, split.train.item] = True
        return ui, seen, rng

    def fit(self, split: Split, seed: int = 0, verbose: bool = False,
            epochs: int | None = None, on_epoch=None) -> "CCR":
        cfg = self.cfg
        ui, seen, rng = self._init(split, seed)
        users = np.flatnonzero(ui.has_items)
        n_epochs = epochs or cfg.epochs
        for epoch in range(n_epochs):
            total = 0.0
            n_samples_epoch = 0
            for u in rng.permutation(users):
                total += self._train_user(u, ui, seen, rng)
                n_samples_epoch += int(ui.counts[u] * (1 + cfg.rho))
            self.loss_history_.append(total / max(n_samples_epoch, 1))
            if verbose and (epoch + 1) % 5 == 0:
                print(f"[CCR] epoch {epoch + 1}/{n_epochs} mean loss {self.loss_history_[-1]:.4f}")
            if on_epoch is not None:
                self._build_context_cache(ui)
                if on_epoch(epoch + 1, self) is False:
                    break
        self._build_context_cache(ui)
        return self

    # ------------------------------------------------------------------ #
    def _train_user(self, u, ui: UserIndex, seen: np.ndarray, rng) -> float:
        cfg = self.cfg
        items = ui.items_of(u)
        ratings = ui.ratings_of(u)
        if len(items) == 0:
            return 0.0
        levels = np.array([self.level_map_[float(r)] for r in ratings], dtype=np.int64)
        n_per_level = np.bincount(levels, minlength=len(self.levels_)).astype(np.float64)

        # context of user u (before excluding the target item)
        c_u = np.zeros(cfg.dim)
        if cfg.use_context:
            for l in range(len(self.levels_)):
                idx = items[levels == l]
                if len(idx):
                    c_u += self.M_[l][idx].sum(axis=0) / np.sqrt(len(idx))

        # observed samples: positives / observed negatives
        thr = float(ratings.mean())
        y_obs = np.where(ratings >= thr, 1.0, -1.0)
        # sampled unobserved negatives
        n_neg = cfg.rho * len(items)
        neg_items = self._sample_negatives(u, seen, n_neg, rng, exclude=items)

        samp_items = np.concatenate([items, neg_items])
        samp_y = np.concatenate([y_obs, -np.ones(len(neg_items))])
        n_s = len(samp_items)
        if n_s == 0:
            return 0.0

        # per-sample context: exclude the target item for observed pairs
        c_s = np.tile(c_u, (n_s, 1))
        c_s_obs = self.M_[levels, items] / np.sqrt(n_per_level[levels])[:, None]
        c_s[:len(items)] -= c_s_obs

        base = self.U_[u][None, :] + c_s                    # (n_s, d)
        scores = self.mu_ + self.bu_[u] + self.bi_[samp_items] + np.einsum(
            "nd,nd->n", base, self.V_[samp_items]
        )
        z = samp_y * scores
        # d(-log sigmoid(z))/d(score) = -y * sigmoid(-z)
        g = np.empty_like(z)
        pos = z >= 0
        ez = np.exp(-z[pos])
        g[pos] = -samp_y[pos] * ez / (1.0 + ez)
        en = np.exp(z[~pos])
        g[~pos] = -samp_y[~pos] / (1.0 + en)
        loss = float(np.logaddexp(0.0, -z).sum())

        G = (g[:, None] * self.V_[samp_items]).sum(axis=0)   # d, sum like per-sample SGD
        V_old = self.V_[samp_items].copy()

        # ---- context embeddings (using the pre-update V) ------------------
        # dL/dM[l][i'] = (1/sqrt(n_l)) * sum_s(g_s * V_{i_s})   for i' != i_s;
        # the target item of an observed sample is excluded from its own
        # context, so its gradient loses that single sample's contribution.
        if cfg.use_context:
            for l in range(len(self.levels_)):
                idx = items[levels == l]
                if len(idx) == 0:
                    continue
                scale = 1.0 / np.sqrt(len(idx))
                self.M_[l][idx] -= cfg.lr * (G[None, :] * scale + cfg.reg * self.M_[l][idx])
            self.M_[levels, items] += (
                cfg.lr * g[: len(items)][:, None] * V_old[: len(items)]
                * (1.0 / np.sqrt(n_per_level[levels]))[:, None]
            )

        # ---- biases / factors ---------------------------------------------
        self.bu_[u] -= cfg.lr * (g.sum() + cfg.reg * self.bu_[u] * n_s)
        self.U_[u] -= cfg.lr * (G + cfg.reg * self.U_[u] * n_s)
        self.bi_[samp_items] -= cfg.lr * (g + cfg.reg * self.bi_[samp_items])
        self.V_[samp_items] -= cfg.lr * (
            g[:, None] * base + cfg.reg * self.V_[samp_items]
        )
        return loss

    # ------------------------------------------------------------------ #
    def _sample_negatives(self, u, seen, n_neg, rng, exclude=None) -> np.ndarray:
        if n_neg <= 0:
            return np.empty(0, dtype=np.int64)
        out = []
        need = n_neg
        while need > 0:
            cand = rng.integers(0, self.n_items_, size=max(need * 2, 32))
            cand = cand[~seen[u, cand]]
            out.append(cand[:need])
            need -= len(out[-1])
        return np.concatenate(out) if out else np.empty(0, dtype=np.int64)

    # ------------------------------------------------------------------ #
    def _build_context_cache(self, ui: UserIndex) -> None:
        self.C_ = np.zeros((self.n_users_, self.cfg.dim))
        if not self.cfg.use_context:
            return
        for u in np.flatnonzero(ui.has_items):
            items = ui.items_of(u)
            ratings = ui.ratings_of(u)
            levels = np.array([self.level_map_[float(r)] for r in ratings], dtype=np.int64)
            c = np.zeros(self.cfg.dim)
            for l in range(len(self.levels_)):
                idx = items[levels == l]
                if len(idx):
                    c += self.M_[l][idx].sum(axis=0) / np.sqrt(len(idx))
            self.C_[u] = c

    def score(self, users: np.ndarray) -> np.ndarray:
        users = np.asarray(users, dtype=np.int64)
        s = (self.mu_ + self.bu_[users][:, None] + self.bi_[None, :]
             + (self.U_[users] + self.C_[users]) @ self.V_.T)
        return np.clip(s, -1e6, 1e6).astype(np.float32)


# keep the mask variable deletion harmless for linters
__all__ = ["CCR", "CCRConfig"]
