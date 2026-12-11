"""Upload validation for the web demo (part 3): CSV in -> JSON verdict out.

This is the framework-agnostic business logic behind the "上传 → 校验" step.
It mirrors exactly what ``recsys.data.load_csv`` will do, so the numbers the
page shows are the numbers training will see:

* column aliasing  (user_id/user/reviewerID/userId, item_id/item/asin/movieId, rating/overall/score)
* drop rows with NaN in the three required columns
* keep only the latest row per (user, item) by timestamp
* iterative k-core with ``min_user=3`` / ``min_item=1`` (the loader defaults)

Usage (CLI, handy for a quick check):

    python webapp/validate.py --data data/amazon_digital_music.csv

Usage (from Flask/FastAPI):

    from webapp.validate import validate_upload
    report = validate_upload("/tmp/upload.csv")
    if report["verdict"] == "REJECT":
        return jsonify(report), 400
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from pathlib import Path

import pandas as pd

# loader defaults that silently reshape uploaded data -> must be surfaced
MIN_USER = 3
MIN_ITEM = 1
MAX_ROWS = 2_000_000

USER_ALIASES = ("user_id", "user", "reviewerID", "userId", "userid")
ITEM_ALIASES = ("item_id", "item", "asin", "movieId", "itemid")
RATING_ALIASES = ("rating", "overall", "score", "stars")
TIME_ALIASES = ("timestamp", "unixReviewTime", "time", "ts")

SPEC = {"user": USER_ALIASES, "item": ITEM_ALIASES,
        "rating": RATING_ALIASES, "timestamp": TIME_ALIASES}


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _detect_encoding(path: Path) -> str:
    for enc in ("utf-8-sig", "utf-8", "gbk", "latin-1"):
        try:
            with open(path, "r", encoding=enc) as fh:
                fh.read(8192)
            return enc
        except (UnicodeDecodeError, LookupError):
            continue
    return "utf-8"


def _detect_delimiter(path: Path, encoding: str) -> str:
    try:
        with open(path, "r", encoding=encoding) as fh:
            sample = fh.read(65536)
        return csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except Exception:  # noqa: BLE001 - fall back to the documented default
        return ","


def _pick(columns, aliases) -> str | None:
    lower = {c.lower().strip(): c for c in columns}
    for alias in aliases:
        if alias.lower() in lower:
            return lower[alias.lower()]
    return None


def _reject(reason: str, **extra) -> dict:
    out = {"verdict": "REJECT", "ok": False, "reason": reason, "warnings": []}
    out.update(extra)
    return out


def _preview(df: pd.DataFrame, cols: dict, has_time: bool, n: int = 5) -> list[dict]:
    """First rows in the canonical column naming, JSON-safe."""
    fields = [(cols["user"], "user_id"), (cols["item"], "item_id"),
              (cols["rating"], "rating")]
    if has_time:
        fields.append((cols["timestamp"], "timestamp"))
    rows = []
    for _, r in df.head(n).iterrows():
        item = {}
        for src, dst in fields:
            v = r[src]
            item[dst] = v.item() if hasattr(v, "item") else v
        rows.append(item)
    return rows


# --------------------------------------------------------------------------- #
# main entry point
# --------------------------------------------------------------------------- #
def validate_upload(path: str | Path, *, min_user: int = MIN_USER,
                    min_item: int = MIN_ITEM, max_rows: int = MAX_ROWS,
                    allow_out_of_scale: bool = False) -> dict:
    p = Path(path)
    if not p.exists():
        return _reject(f"文件不存在: {p}")
    if p.stat().st_size == 0:
        return _reject("文件是空的（0 字节）")

    encoding = _detect_encoding(p)
    delimiter = _detect_delimiter(p, encoding)
    try:
        head = pd.read_csv(p, nrows=5, encoding=encoding, sep=delimiter)
    except Exception as exc:  # noqa: BLE001 - any parse error is a user-facing message
        return _reject(f"无法按 CSV 解析: {type(exc).__name__}: {exc}")

    cols = {key: _pick(head.columns, aliases) for key, aliases in SPEC.items()}
    missing = [k for k in ("user", "item", "rating") if cols[k] is None]
    if missing:
        return _reject(
            "缺少必需列：" + "、".join(missing),
            found_columns=list(head.columns),
            accepted={"user": list(USER_ALIASES), "item": list(ITEM_ALIASES),
                      "rating": list(RATING_ALIASES)},
        )

    keep = [c for c in cols.values() if c]
    try:
        df = pd.read_csv(p, usecols=keep, encoding=encoding, sep=delimiter)
    except Exception as exc:  # noqa: BLE001
        return _reject(f"读取失败: {type(exc).__name__}: {exc}")

    if len(df) > max_rows:
        return _reject(
            f"数据过大：{len(df):,} 行 > 上限 {max_rows:,} 行。"
            "请先做 5-core 过滤或按子类拆分后再上传"
        )

    has_time = cols["timestamp"] is not None
    raw_rows = len(df)
    for c in keep:
        df[c] = df[c].astype(str) if c in (cols["user"], cols["item"]) else pd.to_numeric(
            df[c], errors="coerce")

    df = df.dropna(subset=[cols["user"], cols["item"], cols["rating"]]).copy()
    nan_dropped = raw_rows - len(df)
    if df.empty:
        return _reject("去掉空值后没有任何可用行（检查 rating 列是否为文本/空）")

    warnings: list[str] = []
    df["__t"] = (pd.to_numeric(df[cols["timestamp"]], errors="coerce").fillna(0)
                 if has_time else range(len(df)))
    before_dedupe = len(df)
    df = df.sort_values([cols["user"], cols["item"], "__t"]).drop_duplicates(
        [cols["user"], cols["item"]], keep="last")
    dup_dropped = before_dedupe - len(df)

    # iterative k-core, exactly like recsys.data._prepare
    while True:
        n_before = len(df)
        uc = df.groupby(cols["user"])[cols["item"]].transform("size")
        ic = df.groupby(cols["item"])[cols["user"]].transform("size")
        df = df[(uc >= min_user) & (ic >= min_item)]
        if len(df) == n_before:
            break
    if df.empty:
        return _reject(
            f"按 min_user={min_user} 过滤后没有任何交互（用户平均评分条数太少）",
            warnings=[f"原始 {raw_rows:,} 行在上传数据中没有一条能留下"],
        )

    cold_dropped = before_dedupe - dup_dropped - len(df)
    n_users = df[cols["user"]].nunique()
    n_items = df[cols["item"]].nunique()
    ratings = df[cols["rating"]].astype(float)
    n = len(df)
    sparsity = 1.0 - n / float(n_users * n_items)
    r_min, r_max = float(ratings.min()), float(ratings.max())

    if cold_dropped > 0:
        warnings.append(
            f"训练会丢弃 {cold_dropped:,} 条交互：评分数 < {min_user} 的用户"
            f"（这是加载器默认行为，页面需提前告知）"
        )
    if nan_dropped:
        warnings.append(f"{nan_dropped:,} 行因 user/item/rating 为空被丢弃")
    if dup_dropped:
        warnings.append(f"{dup_dropped:,} 行是同一用户对同一物品的重复评分，将保留时间最新的一条")
    if not has_time:
        warnings.append("没有时间戳列：划分会退化为按文件行序，“最后一条 5 分”没有时间意义")
    if n_users == 943 and n_items == 1682:
        warnings.append("用户/物品数与 MovieLens-100K 完全一致：这仍是 MovieLens，不能当第二个数据集")
    if n_users < 100:
        warnings.append(f"用户数只有 {n_users:,}，评估波动会很大")
    if sparsity > 0.9995:
        warnings.append(f"稀疏度 {sparsity:.4%} 极高，排序指标可能接近 0，属正常但难区分算法")
    if (ratings % 1 != 0).mean() > 0.5:
        warnings.append("评分大量为非整数，确认不是把平均值/置信度当成了评分")

    scale_ok = 0.5 <= r_min and r_max <= 5.0
    if not scale_ok:
        warnings.append(
            f"评分尺度 {r_min:g}–{r_max:g} 超出 1–5：CCR 用用户均分做阈值、BPR 在 4 分二值化，"
            "结果会与课程实验不可比（需要用户勾选确认才能继续）"
        )

    # 训练耗时经验式，用本仓库两次真实运行拟合（4 模型合计 / seed，单位：分钟）：
    #   MovieLens-100K : 100,000 评分, 943x1682  网格 -> 37.4 s/seed
    #   Amazon Dig.Mus.:  64,706 评分, 5541x3568 网格 -> 206.1 s/seed
    # cost ≈ a*n_ratings + b*(n_users*n_items)，BPR/CCR 的开销主要由用户×物品网格决定
    est_seconds = 2.2e-4 * n + 9.7e-6 * (n_users * n_items)
    est_seconds = max(est_seconds, 30.0)   # 小数据集也会有固定开销（每 epoch 的掩码/负采样）
    est_1_seed = round(est_seconds / 60, 1)
    est_3_seed = round(est_1_seed * 3, 1)
    if est_1_seed > 20:
        warnings.append(
            f"单 seed 预计 {est_1_seed:.0f} 分钟（用户×物品网格 {n_users * n_items:,}），"
            "建议只跑演示用 seed 或先做 k-core 下采样"
        )

    verdict = "WARN" if warnings else "OK"
    return {
        "verdict": verdict,
        "ok": True,
        "requires_confirm": (not scale_ok) and not allow_out_of_scale,
        "file": {"name": p.name, "size_bytes": p.stat().st_size,
                 "encoding": encoding, "delimiter": "tab" if delimiter == "\t" else delimiter},
        "columns_used": {k: v for k, v in cols.items() if v},
        "stats": {
            "n_users": int(n_users), "n_items": int(n_items), "n_ratings": int(n),
            "sparsity": round(sparsity, 6),
            "rating_min": r_min, "rating_max": r_max,
            "rating_mean": round(float(ratings.mean()), 4),
        },
        "filters": {"rows_raw": int(raw_rows), "rows_used": int(n),
                    "nan_dropped": int(nan_dropped), "duplicate_dropped": int(dup_dropped),
                    "cold_user_dropped": int(cold_dropped),
                    "min_user": min_user, "min_item": min_item},
        "estimated_minutes": {"1_seed": est_1_seed, "3_seeds": est_3_seed},
        "warnings": warnings,
        "preview": _preview(df, cols, has_time),
        "sample_users": df[cols["user"]].drop_duplicates().head(10).tolist(),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--allow-out-of-scale", action="store_true")
    args = ap.parse_args()
    report = validate_upload(args.data, allow_out_of_scale=args.allow_out_of_scale)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report.get("ok") else 2


if __name__ == "__main__":
    raise SystemExit(main())
