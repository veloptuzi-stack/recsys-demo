"""Small service layer for the web demo (part 3 integration).

Typical use from a Flask/FastAPI backend::

    from recsys.service import RecService
    svc = RecService.from_csv("uploaded_ratings.csv")
    svc.fit()
    metrics = svc.evaluate()            # list[dict], one row per algorithm
    best = svc.best_model               # "bpr"
    recs = svc.recommend(user_id=42, k=10)   # original item ids + titles

The service intentionally trains on the same split / metrics as the offline
experiments, so what the web page shows matches the report.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import configs
from .data import Dataset, load_csv, load_movielens, leave_last_relevant_out
from .experiment import build_split, fit_model, make_model, make_val_eval
from .metrics import evaluate_ranking


@dataclass
class RecService:
    dataset: Dataset
    split_kind: str = "relevant"

    def __post_init__(self):
        self.split = build_split(self.dataset, self.split_kind)
        self.models: dict = {}
        self.metrics: pd.DataFrame | None = None
        self.best_model: str | None = None
        self.train_seconds: float = 0.0

    # ------------------------------------------------------------------ #
    @classmethod
    def from_csv(cls, path: str | Path, **kwargs) -> "RecService":
        if str(path).lower().endswith(".csv"):
            ds = load_csv(path, **kwargs)
        else:
            ds = load_movielens(path, **kwargs)
        return cls(ds)

    def fit(self, keys=("pop", "pmf", "bpr", "ccr"), seed: int = 0) -> "RecService":
        val_eval = make_val_eval(self.split)
        t0 = time.time()
        for key in keys:
            self.models[key] = fit_model(key, make_model(key), self.split, seed, val_eval)
        self.train_seconds = time.time() - t0
        return self

    def evaluate(self, ks=(5, 10)) -> pd.DataFrame:
        rows = []
        for key, model in self.models.items():
            res = evaluate_ranking(model, self.split, ks=ks)
            row = {k: v for k, v in res.metrics.items()
                   if isinstance(v, (int, float))}
            row["model"] = key
            rows.append(row)
        self.metrics = pd.DataFrame(rows).set_index("model")
        if "NDCG@10" in self.metrics:
            self.best_model = str(self.metrics["NDCG@10"].idxmax())
        return self.metrics

    # ------------------------------------------------------------------ #
    def recommend(self, user_id: int, k: int = 10, model: str | None = None) -> list[dict]:
        """Top-k items for one *original* user id, excluding seen training items."""
        model = model or self.best_model or "bpr"
        if model not in self.models:
            raise KeyError(f"{model} not fitted")
        try:
            u = int(np.flatnonzero(self.dataset.user_ids == user_id)[0])
        except IndexError as exc:
            raise KeyError(f"unknown user id {user_id}") from exc
        scores = self.models[model].score(np.array([u]))[0].astype(np.float64)
        seen = self.split.train.item[self.split.train.user == u]
        seen_val = self.split.val.item[self.split.val.user == u]
        scores[np.concatenate([seen, seen_val])] = -np.inf
        top = np.argsort(-scores)[:k]
        out = []
        for rank, i in enumerate(top, 1):
            out.append({
                "rank": rank,
                "item_id": int(self.dataset.item_ids[i]),
                "title": (str(self.dataset.item_titles[i])
                          if self.dataset.item_titles is not None else str(int(self.dataset.item_ids[i]))),
                "score": float(scores[i]),
            })
        return out

    def summary(self) -> dict:
        stats = self.dataset.stats()
        return {
            "dataset": stats,
            "split": self.split.config,
            "n_train": len(self.split.train),
            "n_val": len(self.split.val),
            "n_test": len(self.split.test),
            "test_fingerprint": self.split.fingerprint(),
            "train_seconds": round(self.train_seconds, 2),
            "best_model": self.best_model,
            "metrics": (self.metrics.reset_index().to_dict(orient="records")
                        if self.metrics is not None else []),
        }
