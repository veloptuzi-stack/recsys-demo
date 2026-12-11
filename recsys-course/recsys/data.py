"""Data loading, preprocessing and reproducible dataset splitting.

Two public entry points:

* :func:`load_movielens`   -- MovieLens-100K style ``u.data`` (tab separated).
* :func:`load_csv`         -- any explicit-feedback CSV with user/item/rating columns.

Both return a :class:`Dataset` holding a normalised ``pandas.DataFrame`` with the
columns ``u`` (0-based user index), ``i`` (0-based item index), ``r`` (rating) and
``t`` (timestamp).  Splitting is done by :func:`leave_one_out` or
:func:`random_per_user` and returns a :class:`Split` that can be written to disk
so that every team member evaluates on *exactly* the same data.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- #
# Containers
# --------------------------------------------------------------------------- #
@dataclass
class Interactions:
    """A set of (user, item, rating) triples with 0-based indices."""

    user: np.ndarray
    item: np.ndarray
    rating: np.ndarray
    timestamp: np.ndarray | None = None

    def __len__(self) -> int:
        return int(self.user.shape[0])

    def subset(self, mask: np.ndarray) -> "Interactions":
        ts = None if self.timestamp is None else self.timestamp[mask]
        return Interactions(self.user[mask], self.item[mask], self.rating[mask], ts)


@dataclass
class Dataset:
    name: str
    df: pd.DataFrame
    n_users: int
    n_items: int
    user_ids: np.ndarray
    item_ids: np.ndarray
    item_titles: np.ndarray | None = None
    meta: dict = field(default_factory=dict)

    @property
    def n_ratings(self) -> int:
        return int(self.df.shape[0])

    @property
    def sparsity(self) -> float:
        return 1.0 - self.n_ratings / float(self.n_users * self.n_items)

    def stats(self) -> dict:
        counts = self.df.groupby("u").size().to_numpy()
        icounts = self.df.groupby("i").size().to_numpy()
        return {
            "dataset": self.name,
            "n_users": self.n_users,
            "n_items": self.n_items,
            "n_ratings": self.n_ratings,
            "sparsity": round(self.sparsity, 6),
            "rating_min": float(self.df["r"].min()),
            "rating_max": float(self.df["r"].max()),
            "rating_mean": round(float(self.df["r"].mean()), 4),
            "user_ratings_min": int(counts.min()),
            "user_ratings_median": float(np.median(counts)),
            "user_ratings_max": int(counts.max()),
            "item_ratings_min": int(icounts.min()),
            "item_ratings_median": float(np.median(icounts)),
            "item_ratings_max": int(icounts.max()),
        }


@dataclass
class Split:
    """Train / validation / test partition plus index metadata."""

    name: str
    train: Interactions
    val: Interactions
    test: Interactions
    n_users: int
    n_items: int
    user_ids: np.ndarray
    item_ids: np.ndarray
    item_titles: np.ndarray | None = None
    config: dict = field(default_factory=dict)

    # -- persistence ------------------------------------------------------- #
    def to_dir(self, out_dir: str | Path) -> Path:
        """Write split.csv files + manifest so results are reproducible."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        for part, inter in (("train", self.train), ("val", self.val), ("test", self.test)):
            frame = pd.DataFrame(
                {
                    "user_id": self.user_ids[inter.user],
                    "item_id": self.item_ids[inter.item],
                    "rating": inter.rating,
                }
            )
            if inter.timestamp is not None:
                frame["timestamp"] = inter.timestamp
            frame.to_csv(out / f"{part}.csv", index=False)
        manifest = {
            "name": self.name,
            "n_users": self.n_users,
            "n_items": self.n_items,
            "n_train": len(self.train),
            "n_val": len(self.val),
            "n_test": len(self.test),
            "config": self.config,
        }
        (out / "split.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return out

    def fingerprint(self) -> str:
        """Stable hash of the test pairs, used to detect accidental split drift."""
        h = hashlib.sha1()
        for arr in (self.test.user, self.test.item):
            h.update(np.ascontiguousarray(arr, dtype=np.int64).tobytes())
        return h.hexdigest()[:12]


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def _finalise(
    df: pd.DataFrame,
    name: str,
    user_ids: np.ndarray,
    item_ids: np.ndarray,
    item_titles: np.ndarray | None,
    meta: dict,
) -> Dataset:
    return Dataset(
        name=name,
        df=df,
        n_users=len(user_ids),
        n_items=len(item_ids),
        user_ids=user_ids,
        item_ids=item_ids,
        item_titles=item_titles,
        meta=meta,
    )


def _prepare(
    raw: pd.DataFrame,
    name: str,
    user_col: str = "user",
    item_col: str = "item",
    rating_col: str = "rating",
    time_col: str | None = "timestamp",
    min_user: int = 3,
    min_item: int = 1,
    min_rating: float | None = None,
    max_rating: float | None = None,
) -> Dataset:
    """Clean, filter and re-index an explicit-feedback table."""
    cols = [user_col, item_col, rating_col]
    if time_col and time_col in raw.columns:
        cols.append(time_col)
    df = raw.loc[:, cols].dropna().copy()
    rename = {user_col: "u", item_col: "i", rating_col: "r"}
    if time_col and time_col in df.columns:
        rename[time_col] = "t"
    df = df.rename(columns=rename)
    df["r"] = df["r"].astype(np.float64)
    if "t" in df.columns:
        df["t"] = df["t"].astype(np.int64)
    else:
        df["t"] = np.arange(len(df), dtype=np.int64)

    if min_rating is not None:
        df = df[df["r"] >= min_rating]
    if max_rating is not None:
        df = df[df["r"] <= max_rating]

    # one rating per (user, item): keep the most recent one
    df = df.sort_values(["u", "i", "t"]).drop_duplicates(["u", "i"], keep="last")

    # iterative k-core filtering (a user/item may fall below the threshold after
    # the other side is filtered)
    while True:
        before = len(df)
        ucount = df.groupby("u")["i"].transform("size")
        icount = df.groupby("i")["u"].transform("size")
        df = df[(ucount >= min_user) & (icount >= min_item)]
        if len(df) == before:
            break
    if df.empty:
        raise ValueError("no interactions left after filtering")

    # support both integer ids (MovieLens) and string ids (Amazon reviewerID/asin)
    u_codes, u_values = pd.factorize(df["u"], sort=True)
    i_codes, i_values = pd.factorize(df["i"], sort=True)
    df["u"] = u_codes.astype(np.int64)
    df["i"] = i_codes.astype(np.int64)
    user_ids = np.asarray(u_values)
    item_ids = np.asarray(i_values)
    df = df.sort_values(["u", "t", "i"]).reset_index(drop=True)

    titles = None
    return _finalise(df, name, user_ids, item_ids, titles, meta={
        "min_user": min_user, "min_item": min_item, "source": name,
    })


def load_movielens(
    path: str | Path,
    min_user: int = 3,
    min_item: int = 1,
    min_rating: float | None = None,
) -> Dataset:
    """Load MovieLens-100K ``u.data`` (or ``ratings.csv`` from newer releases).

    ``path`` may point to ``u.data`` itself or to the directory that contains it.
    """
    p = Path(path)
    if p.is_dir():
        candidates = [p / "u.data", p / "ratings.csv", p / "ratings.dat"]
        p = next((c for c in candidates if c.exists()), None)  # type: ignore[assignment]
        if p is None:
            raise FileNotFoundError(f"no u.data / ratings.csv under {path}")
    if p.suffix.lower() == ".csv":
        raw = pd.read_csv(p)
        raw = raw.rename(columns={"userId": "user", "movieId": "item", "rating": "rating",
                                  "timestamp": "timestamp"})
    else:
        raw = pd.read_csv(
            p, sep="\t", names=["user", "item", "rating", "timestamp"], engine="python"
        )
    ds = _prepare(raw, name=p.parent.name, min_user=min_user, min_item=min_item,
                  min_rating=min_rating)
    item_file = p.parent / "u.item"
    if item_file.exists() and ds.n_items:
        items = pd.read_csv(
            item_file, sep="|", encoding="latin-1", header=None,
            usecols=[0, 1], names=["id", "title"],
        )
        title_map = dict(zip(items["id"], items["title"]))
        ds.item_titles = np.array(
            [title_map.get(int(i), str(int(i))) for i in ds.item_ids], dtype=object
        )
    ds.meta["path"] = str(p)
    return ds


def load_csv(
    path: str | Path,
    user_col: str = "user",
    item_col: str = "item",
    rating_col: str = "rating",
    time_col: str | None = "timestamp",
    name: str | None = None,
    **kwargs,
) -> Dataset:
    """Load an arbitrary explicit-feedback CSV (Amazon reviews, Netflix, ...)."""
    p = Path(path)
    raw = pd.read_csv(p)

    def _pick(preferred: str, aliases: tuple[str, ...]) -> str:
        if preferred in raw.columns:
            return preferred
        for alias in aliases:
            if alias in raw.columns:
                return alias
        return preferred

    user_col = _pick(user_col, ("user_id", "reviewerID", "userId", "user"))
    item_col = _pick(item_col, ("item_id", "asin", "movieId", "item"))
    rating_col = _pick(rating_col, ("rating", "overall", "score"))
    time_col = _pick(time_col or "", ("timestamp", "unixReviewTime", "time")) or None

    missing = {user_col, item_col, rating_col} - set(raw.columns)
    if missing:
        raise ValueError(f"{p} is missing columns: {sorted(missing)}")
    if time_col not in raw.columns:
        time_col = None
    return _prepare(
        raw, name or p.stem, user_col=user_col, item_col=item_col,
        rating_col=rating_col, time_col=time_col, **kwargs,
    )


# --------------------------------------------------------------------------- #
# Splitting
# --------------------------------------------------------------------------- #
def _to_interactions(df: pd.DataFrame) -> Interactions:
    ts = df["t"].to_numpy(dtype=np.int64) if "t" in df else None
    return Interactions(
        df["u"].to_numpy(dtype=np.int64),
        df["i"].to_numpy(dtype=np.int64),
        df["r"].to_numpy(dtype=np.float64),
        ts,
    )


def _make_split(dataset: Dataset, train_df, val_df, test_df, config: dict) -> Split:
    return Split(
        name=dataset.name,
        train=_to_interactions(train_df),
        val=_to_interactions(val_df),
        test=_to_interactions(test_df),
        n_users=dataset.n_users,
        n_items=dataset.n_items,
        user_ids=dataset.user_ids,
        item_ids=dataset.item_ids,
        item_titles=dataset.item_titles,
        config=config,
    )


def leave_one_out(
    dataset: Dataset, n_val: int = 1, n_test: int = 1, min_train: int = 1
) -> Split:
    """Per-user leave-one-out (course chapter 1): last item -> test, previous -> val.

    ``min_train`` drops users that would keep fewer than this many training
    interactions, so that every evaluated user has something to learn from.
    """
    df = dataset.df.sort_values(["u", "t", "i"]).reset_index(drop=True)
    u = df["u"].to_numpy()
    counts = np.bincount(u, minlength=dataset.n_users)
    keep_users = counts >= (n_val + n_test + min_train)
    if not keep_users.all():
        n_drop = int((~keep_users).sum())
        df = df[keep_users[u]].reset_index(drop=True)
        u = df["u"].to_numpy()
        counts = np.bincount(u, minlength=dataset.n_users)
        print(f"[split] dropped {n_drop} users with < {n_val + n_test + min_train} ratings")
    # rank of each row inside its user, in chronological order
    order = np.argsort(u, kind="stable")
    sorted_u = u[order]
    starts = np.searchsorted(sorted_u, np.arange(dataset.n_users), side="left")
    pos = np.empty(len(df), dtype=np.int64)
    pos[order] = np.arange(len(df)) - starts[sorted_u]
    last = counts[sorted_u] - 1
    is_test = pos > last - n_test
    is_val = (pos <= last - n_test) & (pos > last - n_test - n_val)
    train_df = df[~is_test & ~is_val]
    val_df = df[is_val]
    test_df = df[is_test]
    config = {"kind": "leave_one_out", "n_val": n_val, "n_test": n_test,
              "min_train": min_train}
    return _make_split(dataset, train_df, val_df, test_df, config)


def leave_last_relevant_out(
    dataset: Dataset, threshold: float = 5.0, n_val: int = 1, n_test: int = 1
) -> Split:
    """Leave the last *relevant* (rating >= ``threshold``) item out per user.

    This follows the evaluation protocol of the CCR chapter: training keeps
    every rating (including low ones, which CCR uses as observed negatives),
    while the held-out test target is a high-relevance item.  For MovieLens-100K
    with ``threshold=5`` 895 users have at least two 5-star ratings and can
    therefore contribute both a validation and a test target.
    """
    df = dataset.df.sort_values(["u", "t", "i"]).reset_index(drop=True)
    rel = (df["r"] >= threshold).to_numpy()
    u = df["u"].to_numpy()
    rel_u = u[rel]
    counts = np.bincount(rel_u, minlength=dataset.n_users)
    order = np.argsort(rel_u, kind="stable")
    starts = np.zeros(dataset.n_users + 1, dtype=np.int64)
    np.cumsum(counts, out=starts[1:])
    pos = np.empty(len(rel_u), dtype=np.int64)
    pos[order] = np.arange(len(rel_u)) - starts[rel_u[order]]
    last = counts[rel_u] - 1
    is_test = np.zeros(len(df), dtype=bool)
    is_val = np.zeros(len(df), dtype=bool)
    rel_idx = np.flatnonzero(rel)
    test_pos = pos > last - n_test
    val_pos = (pos <= last - n_test) & (pos > last - n_test - n_val)
    is_test[rel_idx[test_pos]] = True
    is_val[rel_idx[val_pos]] = True
    train_df = df[~is_test & ~is_val]
    config = {"kind": "leave_last_relevant_out", "threshold": threshold,
              "n_val": n_val, "n_test": n_test}
    return _make_split(dataset, train_df, df[is_val], df[is_test], config)


def random_per_user(
    dataset: Dataset, val_ratio: float = 0.1, test_ratio: float = 0.1,
    seed: int = 0, min_train: int = 1,
) -> Split:
    """Random per-user hold-out with a fixed seed (robustness check)."""
    rng = np.random.default_rng(seed)
    df = dataset.df.sort_values(["u", "t", "i"]).reset_index(drop=True)
    u = df["u"].to_numpy()
    counts = np.bincount(u, minlength=dataset.n_users)
    # random permutation inside every user
    rand = rng.random(len(df))
    order = np.lexsort((rand, u))
    starts = np.zeros(dataset.n_users + 1, dtype=np.int64)
    np.cumsum(counts, out=starts[1:])
    pos = np.empty(len(df), dtype=np.int64)
    pos[order] = np.arange(len(df)) - starts[u[order]]
    n_test = np.maximum(1, np.round(counts * test_ratio).astype(int))
    n_val = np.maximum(1, np.round(counts * val_ratio).astype(int))
    is_test = pos >= counts[u] - n_test[u]
    is_val = (pos < counts[u] - n_test[u]) & (pos >= counts[u] - n_test[u] - n_val[u])
    train_df = df[~is_test & ~is_val]
    keep = counts >= (1 + n_test + n_val + min_train)
    if not keep.all():
        raise ValueError("some users have too few ratings for the requested ratios")
    config = {"kind": "random_per_user", "val_ratio": val_ratio,
              "test_ratio": test_ratio, "seed": seed}
    return _make_split(dataset, train_df, df[is_val], df[is_test], config)


# --------------------------------------------------------------------------- #
# Fast per-user index (used by every model)
# --------------------------------------------------------------------------- #
class UserIndex:
    """CSR-like view of the training interactions grouped by user."""

    def __init__(self, inter: Interactions, n_users: int):
        self.n_users = n_users
        self.user = inter.user
        self.item = inter.item
        self.rating = inter.rating
        order = np.argsort(inter.user, kind="stable")
        self._order = order
        self.user = inter.user[order]
        self.item = inter.item[order]
        self.rating = inter.rating[order]
        self.indptr = np.zeros(n_users + 1, dtype=np.int64)
        np.add.at(self.indptr, self.user + 1, 1)
        self.indptr = np.cumsum(self.indptr)
        self.counts = np.diff(self.indptr)
        self.has_items = self.counts > 0

    def items_of(self, u: int) -> np.ndarray:
        return self.item[self.indptr[u]: self.indptr[u + 1]]

    def ratings_of(self, u: int) -> np.ndarray:
        return self.rating[self.indptr[u]: self.indptr[u + 1]]

    def iter_users(self) -> Iterable[int]:
        return np.flatnonzero(self.has_items)

    def mask_matrix(self) -> np.ndarray:
        """Boolean (n_users, n_items) mask of observed training pairs (dense)."""
        raise NotImplementedError
