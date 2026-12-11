"""Unified experiment runner: one split, one metric set, every algorithm.

Usage
-----
    python -m recsys.experiment --data data/ml-100k --out results/ml100k
    python -m recsys.experiment --data path/to/amazon.csv --split relevant

The runner writes everything needed to reproduce and to feed the report / web
demo: the exact split files, per-model-per-seed metrics, per-user metrics, a
markdown summary and the resolved configuration.
"""

from __future__ import annotations

import argparse
import copy
import json
import platform
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from . import configs
from .data import (Dataset, Split, leave_last_relevant_out, leave_one_out,
                   load_csv, load_movielens, random_per_user)
from .metrics import _group_by_user, evaluate_ranking
from .models import BPR, CCR, PMF, Popularity


# --------------------------------------------------------------------------- #
# Split helpers
# --------------------------------------------------------------------------- #
def build_split(ds: Dataset, kind: str, threshold: float = 5.0, seed: int = 0) -> Split:
    if kind == "relevant":
        return leave_last_relevant_out(ds, threshold=threshold)
    if kind == "loo":
        return leave_one_out(ds)
    if kind == "random":
        return random_per_user(ds, seed=seed)
    raise ValueError(f"unknown split: {kind}")


def make_val_eval(split: Split, k: int = 10):
    """Validation NDCG@k; masks training *and* test items in the candidate set."""
    users = np.unique(split.val.user)
    seen = _group_by_user(split.train)
    seen_test = _group_by_user(split.test)
    truth = _group_by_user(split.val)

    def evaluate(model) -> float:
        scores = model.score(users).astype(np.float64)
        for r, u in enumerate(users):
            masked = np.concatenate([seen.get(int(u), np.empty(0, np.int64)),
                                     seen_test.get(int(u), np.empty(0, np.int64))])
            scores[r, masked] = -np.inf
        part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(scores, part, axis=1), axis=1)
        top = np.take_along_axis(part, order, axis=1)
        ndcg = []
        for r, u in enumerate(users):
            pos = np.flatnonzero(np.isin(top[r], truth[int(u)]))
            ndcg.append(np.sum(1.0 / np.log2(pos + 2)) if len(pos) else 0.0)
        return float(np.mean(ndcg))

    return evaluate


# --------------------------------------------------------------------------- #
# Model factory + early stopping
# --------------------------------------------------------------------------- #
def make_model(key: str):
    if key == "pop":
        return Popularity(configs.POP)
    if key == "pmf":
        return PMF(configs.PMF)
    if key == "bpr":
        return BPR(configs.BPR)
    if key == "ccr":
        return CCR(configs.CCR)
    raise ValueError(f"unknown model: {key}")


def fit_model(key: str, model, split: Split, seed: int, val_eval):
    """Fit one model; BPR/CCR use validation NDCG early stopping with snapshots."""
    if key not in ("bpr", "ccr"):
        model.fit(split, seed=seed)
        return model

    best = {"score": -1.0, "model": None, "epoch": 0}
    bad = 0
    patience = configs.PATIENCE[key]
    max_epochs = configs.MAX_EPOCHS[key]

    def on_epoch(epoch: int, m) -> bool:
        nonlocal bad
        score = val_eval(m)
        if score > best["score"] + 1e-5:
            best.update(score=score, model=copy.deepcopy(m), epoch=epoch)
            bad = 0
        else:
            bad += 1
        return bad < patience

    model.fit(split, seed=seed, epochs=max_epochs, on_epoch=on_epoch)
    if best["model"] is not None:
        restored = best["model"]
        restored.best_epoch_ = best["epoch"]
        restored.best_val_ = best["score"]
        return restored
    return model


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #
def run(args) -> pd.DataFrame:
    t_start = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.data.endswith(".csv"):
        ds = load_csv(args.data, name=Path(args.data).stem)
    else:
        ds = load_movielens(args.data)
    split = build_split(ds, args.split, threshold=args.threshold, seed=args.seeds[0])
    split.to_dir(out / "split")
    print(f"[data] {ds.stats()}")
    print(f"[split] {split.config} train={len(split.train)} val={len(split.val)} "
          f"test={len(split.test)} fp={split.fingerprint()}", flush=True)

    val_eval = make_val_eval(split)
    ks = tuple(args.k)
    records, per_user_frames = [], []

    for key in args.models:
        for seed in args.seeds:
            model = make_model(key)
            t0 = time.time()
            model = fit_model(key, model, split, seed, val_eval)
            fit_s = time.time() - t0
            res = evaluate_ranking(model, split, ks=ks)
            m = res.metrics
            m.update(model=key, seed=seed, fit_seconds=round(fit_s, 2))
            records.append(m)
            pu = res.per_user.copy()
            pu.insert(0, "seed", seed)
            pu.insert(0, "model", key)
            per_user_frames.append(pu)
            best = ""
            if hasattr(model, "best_epoch_"):
                best = f" best_ep={model.best_epoch_}"
            print(f"[{key}] seed={seed} fit={fit_s:5.1f}s "
                  f"NDCG@10={m['NDCG@10']:.4f} HR@10={m['HR@10']:.4f} "
                  f"NDCG@5={m['NDCG@5']:.4f}{best}", flush=True)

    df = pd.DataFrame(records)
    df.to_csv(out / "results.csv", index=False)
    pd.concat(per_user_frames).to_csv(out / "per_user.csv", index=False)

    summary = summarise(df, ks)
    summary.to_csv(out / "summary.csv", index=False)
    (out / "summary.md").write_text(to_markdown(summary, ks), encoding="utf-8")

    config_dump = {
        "dataset": ds.stats(),
        "split": split.config,
        "split_fingerprint": split.fingerprint(),
        "models": {
            "pop": asdict(configs.POP),
            "pmf": asdict(configs.PMF),
            "bpr": asdict(configs.BPR),
            "ccr": asdict(configs.CCR),
        },
        "max_epochs": configs.MAX_EPOCHS,
        "patience": configs.PATIENCE,
        "seeds": args.seeds,
        "ks": list(ks),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "runtime_seconds": round(time.time() - t_start, 1),
    }
    (out / "run_config.json").write_text(
        json.dumps(config_dump, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[done] {time.time() - t_start:.1f}s -> {out}")
    return summary


METRIC_ORDER = [
    "Precision@5", "Recall@5", "F1@5", "NDCG@5", "1-call@5", "MRR@5",
    "Precision@10", "Recall@10", "F1@10", "NDCG@10", "1-call@10", "MRR@10",
    "Coverage@max", "AvgPopPercentile@max",
]
MODEL_LABEL = {"pop": "Pop", "pmf": "PMF", "bpr": "BPR", "ccr": "CCR"}


def summarise(df: pd.DataFrame, ks) -> pd.DataFrame:
    cols = [c for c in METRIC_ORDER if c in df.columns]
    rows = []
    for key, group in df.groupby("model", sort=False):
        row = {"model": key, "label": MODEL_LABEL.get(key, key), "n_seeds": len(group)}
        for c in cols:
            row[c + "_mean"] = float(group[c].mean())
            row[c + "_std"] = float(group[c].std(ddof=0))
        row["fit_seconds_mean"] = float(group["fit_seconds"].mean())
        rows.append(row)
    order = {k: i for i, k in enumerate(MODEL_LABEL)}
    return pd.DataFrame(rows).sort_values("model", key=lambda s: s.map(order))


def to_markdown(summary: pd.DataFrame, ks) -> str:
    cols = [c for c in METRIC_ORDER if c + "_mean" in summary.columns]
    header = "| Model | " + " | ".join(cols) + " |"
    sep = "|" + "---|" * (len(cols) + 1)
    lines = [header, sep]
    for _, r in summary.iterrows():
        cells = []
        for c in cols:
            cells.append(f"{r[c + '_mean']:.4f}±{r[c + '_std']:.4f}")
        lines.append(f"| {r['label']} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/ml-100k", help="u.data directory or CSV file")
    ap.add_argument("--split", default="relevant", choices=["relevant", "loo", "random"])
    ap.add_argument("--threshold", type=float, default=5.0,
                    help="relevance threshold for leave-last-relevant-out")
    ap.add_argument("--models", nargs="+", default=["pop", "pmf", "bpr", "ccr"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--k", nargs="+", type=int, default=[5, 10])
    ap.add_argument("--out", default="results/ml100k")
    return ap.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
