"""Dataset sanity check for a new (non-MovieLens) explicit-feedback CSV.

Run before the full experiment:

    python handoff/check_dataset.py --data data/amazon_digital_music.csv

It prints dataset statistics, cold-start shares, a rough runtime estimate for
the 4 algorithms x 3 seeds, and an OK / WARN verdict.  Nothing is modified.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from recsys.data import load_csv


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True, help="CSV with user/item/rating[/timestamp]")
    ap.add_argument("--user-col", default="user_id")
    ap.add_argument("--item-col", default="item_id")
    ap.add_argument("--rating-col", default="rating")
    ap.add_argument("--time-col", default="timestamp")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--json", action="store_true", help="print JSON only")
    args = ap.parse_args()

    path = Path(args.data)
    if not path.exists():
        print(f"[FATAL] 文件不存在: {path}")
        return 2

    # 列名兼容：先按用户给的列名读，读不到再尝试常见别名
    raw = pd.read_csv(path, nrows=5)
    user_col = args.user_col if args.user_col in raw.columns else next(
        (c for c in ("user_id", "user", "reviewerID", "userId") if c in raw.columns), None)
    item_col = args.item_col if args.item_col in raw.columns else next(
        (c for c in ("item_id", "item", "asin", "movieId") if c in raw.columns), None)
    rating_col = args.rating_col if args.rating_col in raw.columns else next(
        (c for c in ("rating", "overall", "score") if c in raw.columns), None)
    if not (user_col and item_col and rating_col):
        print(f"[FATAL] 找不到 user/item/rating 列，实际列名: {list(raw.columns)}")
        return 2
    time_col = args.time_col if args.time_col in raw.columns else None

    try:
        ds = load_csv(str(path), user_col=user_col, item_col=item_col,
                      rating_col=rating_col, time_col=time_col, name=path.stem)
    except Exception as exc:  # noqa: BLE001 - report any parsing problem to the user
        print(f"[FATAL] 读取失败: {type(exc).__name__}: {exc}")
        return 2

    stats = ds.stats()
    users = ds.df.groupby("u").size()
    items = ds.df.groupby("i").size()
    ratings = ds.df["r"]
    n = len(ds.df)
    per_seed_seconds = 0.0004 * n
    total_seconds = per_seed_seconds * args.seeds

    warnings = []
    if stats["n_ratings"] > 2_000_000:
        warnings.append(
            f"评分数 {stats['n_ratings']:,} 偏大：3 seeds 预计 {total_seconds/60:.0f} 分钟，"
            "建议先用 --seeds 0 试跑，或换更小的 5-core 子集"
        )
    if stats["n_users"] == 943 and stats["n_items"] == 1682:
        warnings.append("用户数/物品数与 MovieLens-100K 完全一致：这很可能还是 MovieLens，不能当第二个数据集")
    if stats["n_users"] < 100:
        warnings.append("用户数 < 100，评估波动会很大，建议换更大的数据集")
    if stats["sparsity"] > 0.9995:
        warnings.append(f"稀疏度 {stats['sparsity']:.4f} 极高，排序指标可能接近 0，属正常但难区分算法")
    if ratings.min() < 0:
        warnings.append("存在负评分，确认数据没有把缺失值编码成 -1")
    if time_col is None:
        warnings.append("没有时间戳：划分会退化为按文件行序，报告中需注明")
    if (ratings % 1 != 0).mean() > 0.5:
        warnings.append("评分大量为非整数，确认不是把平均值/置信度当成了评分")
    if (users < 5).mean() > 0.2:
        warnings.append(f"{(users < 5).mean():.0%} 的用户评分数 < 5，冷用户较多")
    if (items < 5).mean() > 0.5:
        warnings.append(f"{(items < 5).mean():.0%} 的物品评分数 < 5，冷物品较多")

    report = {
        "file": str(path),
        "columns_used": {"user": user_col, "item": item_col,
                         "rating": rating_col, "timestamp": time_col},
        "stats": stats,
        "rating_value_counts": {str(k): int(v) for k, v in ratings.value_counts().head(10).items()},
        "users_lt5_share": round(float((users < 5).mean()), 4),
        "items_lt5_share": round(float((items < 5).mean()), 4),
        "estimated_minutes_per_seed": round(per_seed_seconds / 60, 1),
        f"estimated_minutes_{args.seeds}seeds": round(total_seconds / 60, 1),
        "warnings": warnings,
        "verdict": "OK" if not warnings else "WARN",
    }

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if not warnings else 1

    print("=" * 62)
    print(f"数据集      : {stats['dataset']}")
    print(f"文件        : {path}")
    print(f"列映射      : user={user_col}, item={item_col}, rating={rating_col}, time={time_col}")
    print(f"用户 / 物品 : {stats['n_users']:,} / {stats['n_items']:,}")
    print(f"评分数      : {stats['n_ratings']:,}   稀疏度: {stats['sparsity']:.4%}")
    print(f"评分范围    : {stats['rating_min']} – {stats['rating_max']}   均值: {stats['rating_mean']}")
    print(f"每用户评分  : min {stats['user_ratings_min']} / median {stats['user_ratings_median']} / max {stats['user_ratings_max']}")
    print(f"每物品评分  : min {stats['item_ratings_min']} / median {stats['item_ratings_median']} / max {stats['item_ratings_max']}")
    print(f"冷用户(<5)  : {(users < 5).mean():.1%}    冷物品(<5): {(items < 5).mean():.1%}")
    print(f"评分分布    : {report['rating_value_counts']}")
    print(f"预计耗时    : {report['estimated_minutes_per_seed']} 分钟/seed，"
          f"{args.seeds} seeds 约 {report[f'estimated_minutes_{args.seeds}seeds']} 分钟（纯 CPU）")
    print("-" * 62)
    if warnings:
        print("结论: WARN")
        for w in warnings:
            print(f"  - {w}")
        return 1
    print("结论: OK，可以开始跑正式实验")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
