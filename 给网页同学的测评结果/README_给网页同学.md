# 给网页同学：两数据集测评结果（第 3 部分直接用）

这里是我们这组**数据测评部分**的全部产出，两个数据集、同一套划分和指标、4 个系统（Pop 基线 / PMF / BPR / CCR）× 3 个随机种子。网页要做"对比结果 + 推荐最优算法"的话，**大部分数据不用你再算，直接读表即可**。

## 1. 先说结论（网页上要展示的内容）

| 数据集 | 领域 | 用户 | 物品 | 评分 | 稀疏度 | 最优算法 | 最优 NDCG@10 |
|---|---|---|---|---|---|---|---|
| MovieLens-100K | 电影 | 943 | 1,682 | 100,000 | 0.9370 | **BPR** | 0.1292 |
| Amazon Digital Music 5-core | 电商音乐评论 | 5,541 | 3,568 | 64,706 | 0.9967 | **BPR** | 0.0590 |

两个数据集排序完全一致：**BPR > CCR > Pop > PMF**。网页上"推荐最优算法"就取 NDCG@10 最大的那个，两个数据集都是 BPR。

## 2. 目录结构

```
给网页同学的测评结果/
├── README_给网页同学.md          ← 本文件
├── 对比表.csv                     ← 8 行，两数据集 × 4 模型，含均值/标准差，最适合直接渲染
├── 对比表.md                      ← 同上，Markdown 版（写文档用）
├── 最优算法.csv                   ← 每个数据集的最优模型 + NDCG@10（1 行/数据集）
├── 结果/
│   ├── ml100k_relevant/          ← 第一数据集（官方基线，勿改）
│   ├── ml100k_recheck/           ← 第一数据集的复现重跑（补 per_user 明细，见 §6）
│   └── amazon_digital_music/     ← 第二数据集（我这次跑的）
├── 数据集/
│   ├── amazon_digital_music.csv  ← 64,706 行，UTF-8，可直接当"上传演示"数据
│   └── ml-100k/u.data, u.item    ← 原始 MovieLens-100K（u.item 是电影名，可做页面展示）
├── 演示数据/
│   └── demo_amazon.csv           ← 845 用户 / 9,076 行的子集，28 秒跑完 4 个模型
└── 可选_校验脚本/validate.py      ← 上传数据校验（纯 pandas，可选）
```

每个 `结果/<数据集>/` 里：

| 文件 | 内容 | 网页是否需要 |
|---|---|---|
| `summary.csv` / `summary.md` | 4 模型 × 3 seeds 的**均值±标准差** | ✅ 表格/柱状图就用它 |
| `results.csv` | 每个模型 × 每个种子的**全部指标**（12 个指标 + 耗时） | 想要"误差棒"时用 |
| `per_user.csv` | 每个用户在每个模型/种子下的指标（Amazon 63,912 行，6 MB） | ❌ 别塞进接口，太大 |
| `run_config.json` | 数据统计、划分指纹、超参、总耗时 | ✅ 页面显示"实验设置"时用 |
| `split/` | train/val/test + split.json（复现的关键） | ❌ 但请保留 |

## 3. 网页怎么接（两种模式，二选一）

### 模式 A：只展示结果（推荐，秒开）

读 `对比表.csv`：一行一个（数据集 × 模型），字段见 §4。渲染成表格或柱状图都行，`最优算法.csv` 直接给徽章。

```python
import pandas as pd
df = pd.read_csv("对比表.csv")          # 8 行
for ds, g in df.groupby("数据集"):
    g = g.sort_values("NDCG@10", ascending=False)
    best = g.iloc[0]                     # -> BPR
```

### 模式 B：真的跑一次"上传 → 训练 → 对比"

用 `演示数据/demo_amazon.csv`：845 用户 / 843 物品 / 9,076 条，**4 个模型单 seed 共 28 秒**，适合 3–5 分钟录屏。

```bash
python -m recsys.experiment --data 演示数据/demo_amazon.csv --out results/upload_demo --seeds 0
```

全量 `数据集/amazon_digital_music.csv` 也能跑，但**单 seed 约 3.5 分钟**（实测 234 秒），录屏会等太久。

> 如果网页要"用户上传任意 CSV"，最小约定只有一条：**四列 `user_id,item_id,rating,timestamp`**（时间戳可省），列名不同也行，加载器认 `reviewerID/asin/overall`、`userId/movieId` 这些别名。`可选_校验脚本/validate.py` 已经把这些规则封好了，返回值直接能塞进页面。

## 4. `对比表.csv` 字段

| 列 | 说明 |
|---|---|
| `数据集` / `领域` / `结果目录` | 展示用 + 指向明细 |
| `用户数` / `物品数` / `评分数` / `稀疏度` | 数据集概况 |
| `模型` / `model_key` | 展示名（Pop/PMF/BPR/CCR）与内部键（pop/pmf/bpr/ccr） |
| `NDCG@5` / `NDCG@10` / `HR@10` / `Coverage@10` | **均值**（3 seeds） |
| 同名列 `_std` | 标准差 |
| `训练秒数` | 该模型 3 seeds 平均训练时间 |
| `n_seeds` / `划分指纹` / `split` / `threshold` | 实验口径，页面"实验设置"里显示 |
| `n_train` / `n_val` / `n_test` | 划分规模 |
| `运行总耗时秒` | 整套实验耗时 |

## 5. 四条必须注意的坑（都会直接导致页面出错或结果不可比）

1. **Amazon 的 `item_id` 是 asin 字符串**（如 `B0000025F7`），不是数字。任何地方都**不要 `int(item_id)`**——`recsys/service.py` 原来的 `recommend()` 就是这么写的，字符串 id 会直接抛 `ValueError`，我已经验证复现过。
2. **评分只能是 1–5**。CCR 用用户均分做阈值、BPR 在 4 分二值化；上传 1–10 分数据（Netflix 那种）结果会失真，页面应该拦一下。
3. **默认会丢冷用户**：加载器默认 `min_user=3`，评分数 < 3 的用户会被静默删除。演示时如果拿一个只有 1 条评分的用户做推荐，会提示"用户不存在"。
4. **`HR@10` 与 `Recall@10`、`1-call@10` 数值相等**（留一测试只有一个目标），表格里只显示一个就行，别以为是重复列。

## 6. 口径与复现

- 划分：`leave_last_relevant_out`，threshold=5.0，每用户最后一条 5 分作 test、倒数第二条 5 分作 val；**三个随机种子共用同一划分**（这点和 MovieLens 官方基线一致）。
- 指标：Precision/Recall/F1/NDCG@5、@10、1-call、MRR、Coverage、AvgPopPercentile，全部在**全量物品**上排序，已屏蔽训练集与测试集物品。
- 指纹：MovieLens-100K `2952edbe7f98`，Amazon `88cad7f31d14`。指纹一致 = 划分逐行相同。
- 复现命令：

```bash
# 第一数据集
python -m recsys.experiment --data data/ml-100k --out results/ml100k_relevant --seeds 0 1 2
# 第二数据集
python -m recsys.experiment --data data/amazon_digital_music.csv --out results/amazon_digital_music --seeds 0 1 2
```

**关于 `ml100k_recheck/`**：原始交付里第一数据集只有指标表，缺 `split/` 和 `per_user.csv`。我用冻结的划分逻辑重建了 split（指纹与 run_config 完全一致）并重跑了一遍：

- PMF / BPR / CCR 的 3 个种子指标**逐位复现**（6 位小数一致）；
- Pop 有 **1/928 个用户**在 @10 边界翻转（并列热度值的排序差异），NDCG@10 为 0.0598 vs 官方 0.0602，不影响任何模型间结论；
- **以 `ml100k_relevant/summary.csv` 为官方口径**，`ml100k_recheck/` 只用于补 `per_user.csv` 和做复现核验。

## 7. 数据来源

| 数据集 | 来源 | 许可/说明 |
|---|---|---|
| MovieLens-100K | GroupLens，`data/ml-100k/u.data` | 学术使用，随课程分发 |
| Amazon Digital Music 5-core | UCSD/SNAP Amazon Review Data 2014，`reviews_Digital_Music_5.json.gz`（32,052,614 B，SHA256 `BB048E93…821F69`，2026-12-07 下载） | 仅做字段重命名，未过滤/未下采样；5-core 由官方提供 |

## 8. 有疑问

数据口径、指标定义、异常现象找我（数据测评）；模型超参、训练细节找算法同学。第二数据集上有一个待确认项：CCR 与 BPR 的差距从 MovieLens 的 8.2% 扩大到 31.9%，疑似 CCR 训练预算不足（3/3 seed 都在第 54 epoch 截断），已记录在回传模板里，**未经确认不会改任何超参**。
