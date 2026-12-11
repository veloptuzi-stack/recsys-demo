"""Ranking evaluation under one shared protocol.

All models produce a full score vector over the whole item catalogue for every
user.  Items observed in the training set (and, at test time, the validation
item) are masked with ``-inf`` before the top-K list is extracted, so every
algorithm is ranked against exactly the same candidate set -- the standard
"full ranking" protocol used in the course slides (all unrated items compete).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import Split


def _dcg(ranks: np.ndarray, k: int) -> float:
    """Binary-relevance DCG for 0-based ranks that are already < k."""
    return float(np.sum(1.0 / np.log2(ranks + 2.0))) if len(ranks) else 0.0


def _group_by_user(inter) -> dict[int, np.ndarray]:
    """Split an :class:`Interactions` object into ``user -> item array``."""
    if len(inter) == 0:
        return {}
    order = np.argsort(inter.user, kind="stable")
    u = inter.user[order]
    it = inter.item[order]
    boundaries = np.flatnonzero(np.diff(u)) + 1
    out = {}
    for cu, ci in zip(np.split(u, boundaries), np.split(it, boundaries)):
        out[int(cu[0])] = ci
    return out


@dataclass
class EvalResult:
    metrics: dict
    per_user: pd.DataFrame

    def to_dict(self) -> dict:
        return dict(self.metrics)


def evaluate_ranking(
    model,
    split: Split,
    ks: tuple[int, ...] = (5, 10),
    exclude_val: bool = True,
    max_k: int | None = None,
    collect_per_user: bool = True,
) -> EvalResult:
    """Evaluate ``model`` on ``split.test`` and return averaged metrics.

    Metrics per user (binary relevance, ground truth = held-out item(s)):

    * ``Precision@K`` = hits / K
    * ``Recall@K``    = hits / |test items|
    * ``F1@K``        = harmonic mean of the two
    * ``NDCG@K``      = DCG@K / IDCG@K
    * ``HR@K``        = 1 if at least one hit else 0
    * ``1-call@K``    = same definition as HR@K (``>=1`` hit), matching the CCR paper
    * ``MRR@K``       = 1 / rank of the first hit (0 if no hit)
    """
    ks = tuple(sorted(ks))
    max_k = max_k or max(ks)
    n_items = split.n_items

    # ground truth per user (support multiple test items per user)
    test_by_user = _group_by_user(split.test)
    seen_train = _group_by_user(split.train)
    seen_val = _group_by_user(split.val) if exclude_val else {}

    item_counts = np.bincount(split.train.item, minlength=n_items).astype(np.float64)
    pop_rank = np.empty(n_items, dtype=np.float64)
    pop_rank[np.argsort(-item_counts)] = np.arange(n_items) / max(n_items - 1, 1)

    users = np.array(sorted(test_by_user), dtype=np.int64)
    rows = []
    recommended_counter = np.zeros(n_items, dtype=np.int64)

    for start in range(0, len(users), 512):
        block = users[start:start + 512]
        scores = np.asarray(model.score(block), dtype=np.float64)
        if scores.shape != (len(block), n_items):
            raise ValueError(
                f"{model.name}: score() returned {scores.shape}, expected {(len(block), n_items)}"
            )
        for r, u in enumerate(block):
            masked = np.concatenate([seen_train.get(int(u), np.empty(0, np.int64)),
                                     seen_val.get(int(u), np.empty(0, np.int64))])
            if len(masked):
                scores[r, masked] = -np.inf
        kth = min(max_k, n_items - 1)
        part = np.argpartition(-scores, kth=kth, axis=1)[:, :max_k]
        top_scores = np.take_along_axis(scores, part, axis=1)
        order_top = np.argsort(-top_scores, axis=1, kind="stable")
        top = np.take_along_axis(part, order_top, axis=1)

        for r, u in enumerate(block):
            rec = top[r]
            recommended_counter[rec] += 1
            truth = test_by_user[int(u)]
            hit_pos = np.flatnonzero(np.isin(rec, truth))
            n_truth = len(truth)
            n_hits = len(hit_pos)
            row = {"user": int(u), "n_test": n_truth, "n_hits": n_hits}
            for k in ks:
                pos_k = hit_pos[hit_pos < k]
                hits = len(pos_k)
                precision = hits / k
                recall = hits / n_truth if n_truth else 0.0
                f1 = (2 * precision * recall / (precision + recall)) if hits else 0.0
                dcg = _dcg(pos_k, k)
                idcg = _dcg(np.arange(min(n_truth, k)), k)
                ndcg = dcg / idcg if idcg > 0 else 0.0
                mrr = 1.0 / (pos_k[0] + 1) if hits else 0.0
                row[f"Precision@{k}"] = precision
                row[f"Recall@{k}"] = recall
                row[f"F1@{k}"] = f1
                row[f"NDCG@{k}"] = ndcg
                row[f"HR@{k}"] = 1.0 if hits else 0.0
                row[f"1-call@{k}"] = 1.0 if hits else 0.0
                row[f"MRR@{k}"] = mrr
            row["pop_percentile@max"] = float(np.mean(pop_rank[rec[:max_k]]))
            rows.append(row)

    per_user = pd.DataFrame(rows)
    metrics: dict[str, float] = {}
    for col in per_user.columns:
        if col in ("user", "n_test", "n_hits", "pop_percentile@max"):
            continue
        metrics[col] = float(per_user[col].mean())
    metrics["Coverage@max"] = float(np.count_nonzero(recommended_counter) / n_items)
    metrics["AvgPopPercentile@max"] = float(per_user["pop_percentile@max"].mean())
    metrics["n_users"] = float(len(per_user))
    metrics["n_items"] = float(n_items)
    metrics["model"] = model.name
    metrics["split"] = split.name
    return EvalResult(metrics=metrics, per_user=per_user if collect_per_user else pd.DataFrame())
