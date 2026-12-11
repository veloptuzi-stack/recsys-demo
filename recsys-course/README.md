# 推荐系统大作业 · 第一部分：三种推荐算法 + 流行度基线

本仓库是课程大作业**分工 1（推荐算法负责人，25 分）**的完整交付：从课件中选取
**3 种课上学过的推荐算法**，再加 1 个**流行度基线**，在同一数据划分、同一套排序指标下
实现并比较。

| 角色 | 模型 | 课件出处 | 类型 |
|---|---|---|---|
| 基线 | `Pop` | 第 1 章（热门物品） | 非个性化，按训练集评分数排序 |
| 算法 1 | `PMF` | 第 2 章 2.3 矩阵分解（PMF / ALS / SGD） | 评分预测，平方损失 |
| 算法 2 | `BPR` | 第 3 章 3.2 对比方法 | 成对排序，pairwise logistic |
| 算法 3 | `CCR` | 第 3 章 3.2 上下文感知协同排序 | 排序 + 用户偏好上下文，logistic |

> 选择理由：三种算法分别代表**回归式矩阵分解（平方损失）**、**成对排序（BPR）**、
> **带偏好上下文的排序（CCR，课程第 3 章主方法）**，正好对应课件里
> "平方损失不适合排序 → 逻辑损失更合适 → 加入偏好上下文" 的技术脉络；流行度基线
> 用来回答"个性化到底有没有用"。

---

## 1. 快速开始

环境：Python ≥ 3.10，仅依赖 `numpy`、`pandas`（画图用 `Pillow`，可选）。

```bash
cd recsys-course

# 跑主实验：MovieLens-100K，3 个随机种子，4 个模型
python -m recsys.experiment --data data/ml-100k --out results/ml100k_relevant --seeds 0 1 2

# 单元测试（含 CCR 梯度有限差分校验）
python -m unittest discover -s tests -v
```

Windows 下若 `python` 不在 PATH，可用打包环境解释器（见 `docs/part1_report.md`
的"复现环境"一节）。

输出目录 `results/ml100k_relevant/`：

```
split/             train.csv / val.csv / test.csv + split.json（精确复现划分）
results.csv        每个模型 × 每个种子的全部指标
per_user.csv       每个用户 × 每个模型的指标（做配对检验/误差分析）
summary.csv/.md    均值±标准差汇总表
run_config.json    数据统计、划分指纹、超参数、运行时长
figures/           对比图（另存于仓库根目录 figures/）
```

---

## 2. 数据格式

* **MovieLens-100K**：直接指向包含 `u.data` 的目录（仓库已内置 `data/ml-100k/`）。
* **任意显式反馈 CSV**（Amazon review、Netflix、自采数据等）：

```csv
user_id,item_id,rating,timestamp
A1,item_7,5,1510000000
```

```bash
python -m recsys.experiment --data path/to/amazon.csv --split relevant --out results/amazon
```

列名可用参数改：`load_csv(path, user_col=..., item_col=..., rating_col=..., time_col=...)`。
预处理会自动做去重（同一用户-物品保留最新）、k-core 过滤（默认每个用户 ≥3 条）、
连续 ID 重编号。

---

## 3. 统一实验协议（与队友对齐的关键）

* **划分**：`leave_last_relevant_out`（默认）——每个用户**最后一条 5 分记录**做测试，
  倒数第二条 5 分记录做验证，其余全部训练。这对应第 3 章 CCR 论文"测试集为 5 分记录"
  的口径；训练仍使用全部评分（CCR 需要低分作为观测负样本）。
  也提供 `--split loo`（最后一条任意评分）与 `--split random`。
* **候选集**：全体物品减去训练集已交互物品（测试时再减去验证物品），
  **所有模型共用同一候选集**，全量排序，不做负采样近似。
* **指标**：Precision@K、Recall@K、F1@K、NDCG@K、HR@K、1-call@K、MRR@K，
  以及 Coverage@K（目录覆盖率）、AvgPopPercentile@K（推荐物品的平均热门度分位，
  衡量流行度偏置）。K = 5、10。
* **随机性**：划分固定；模型初始化 / 负采样用 seed 0,1,2，报告均值±标准差。
* **调参**：只在验证集上选超参数与 early-stopping epoch，测试集不参与调参。
* **划分指纹**：`split.json` + `fingerprint`（如 `2952edbe7f98`），保证队友拿到的是
  同一份 train/val/test。

---

## 4. 结果（MovieLens-100K，3 seeds，928 个测试用户）

| Model | Prec@5 | Rec@5 | NDCG@5 | NDCG@10 | HR@10 | Coverage@10 | 相对 Pop |
|---|---|---|---|---|---|---|---|
| Pop（基线） | 0.0142 | 0.0711 | 0.0458 | 0.0602 | 0.1164 | 0.0547 | 1.00× |
| PMF | 0.0119 | 0.0593 | 0.0373 | 0.0478 | 0.0920 | 0.1887 | 0.79× |
| **BPR** | **0.0314** | **0.1570** | **0.1050** | **0.1292** | **0.2328** | **0.2358** | **2.15×** |
| CCR | 0.0287 | 0.1437 | 0.0972 | 0.1186 | 0.2101 | 0.2233 | 1.97× |

* BPR 最优：NDCG@10 是流行度基线的 2.1 倍；CCR 次之，且推荐更少扎堆最热门物品。
* PMF 的评分预测不差（随机留出 RMSE 1.031），但把预测评分当排序分数不如 Pop——
  再次说明平方损失不适合排序（详见报告 §6.2–6.4）。
* 消融：相同超参数下 CCR 去掉上下文，NDCG@10 从 0.1186 降到 0.1022；
  BPR 只用 5 分记录作正样本时降到 0.0791（课件论文设置，此时 CCR 反超）。

> 完整 14 列均值±标准差见 `results/ml100k_relevant/summary.md`，逐用户指标见 `per_user.csv`，
> 显著性分析（paired bootstrap）见 `results/ml100k_relevant/analysis.json`。

---

## 5. 代码结构

```
recsys/
  data.py         数据加载、预处理、划分（LOO / 最后相关物品 / 随机）、划分落盘
  metrics.py      全量排序评估：Precision/Recall/F1/NDCG/HR/1-call/MRR/Coverage
  models/
    popularity.py 流行度基线（按评分次数，可选贝叶斯平滑均分）
    pmf.py        PMF：ALS 闭式解 + 用户级 mini-batch SGD
    bpr.py        BPR：pairwise logistic + 负采样
    ccr.py        CCR：偏好上下文 + logistic + 负采样（用户级 mini-batch SGD）
  experiment.py   统一实验入口（划分、训练、早停、评估、落盘）
  configs.py      默认超参数（验证集选定）
  service.py      给系统集成同学调用的服务层（训练→指标→推荐列表）
tests/test_core.py  划分/指标/模型/CCR 梯度有限差分测试
tools/              调参、敏感性实验、画图、demo 脚本
docs/part1_report.md 详细实验报告（公式、协议、结果分析、局限）
```

模型统一接口：

```python
model.fit(split, seed=0)          # split 含 train/val/test
scores = model.score(users)       # (len(users), n_items) 稠密分数
```

---

## 6. 给队友的接口

**数据测评（分工 2）**：直接跑

```bash
python -m recsys.experiment --data <你的数据集.csv> --out results/<名字> --seeds 0 1 2
```

即可得到同协议、同指标的 `summary.md`；把 `results/<名字>/summary.csv` 发回即可横向对比。
若数据是 Amazon review，建议先转成 `user_id,item_id,rating,timestamp` 四列 CSV。
完整交接说明、自检脚本与回传模板见 `handoff/`（打包版：`handoff/数据测评交接包.zip`）。

**系统集成（分工 3）**：

```python
from recsys.service import RecService
svc = RecService.from_csv("uploaded.csv")
svc.fit()                 # 训练 Pop/PMF/BPR/CCR
svc.evaluate()            # DataFrame：每个算法的指标
svc.best_model            # 例如 "bpr"
svc.recommend(user_id=1, k=10)   # [{rank,item_id,title,score}, ...]
svc.summary()             # 可直接 jsonify 给前端
```

上传数据 → 校验列 → `RecService` 训练 → `evaluate()` 出对比表 → `recommend()` 出推荐，
与离线实验完全同一套划分/指标。

**论文（分工 4）**：`docs/part1_report.md` 已包含算法公式、划分方案、结果表、消融与
显著性分析，可直接取用；表格数据在 `results/ml100k_relevant/`。

---

## 7. 实现要点（防"调包"质疑）

* **PMF**：ALS 每步解带偏置的岭回归
  `θ = (XᵀX + λI)⁻¹Xᵀy`（`X=[1, q_i]`，`θ=[b_u, p_u]`）；另实现 SGD。
* **BPR**：`−log σ(x_uij)` 的成对梯度，逐对负采样，L2 正则；显式评分按 ≥4 二值化，
  1–3 分不作为正样本。
* **CCR**：按用户均分构造正/负样本，额外采样 `ρ|R|` 个未观测负样本；
  上下文 `C_u = Σ_r 1/√|I_u^r∖{i}| Σ_{i'∈I_u^r∖{i}} M^r_{i'}`；
  用逻辑损失；用户级 mini-batch 聚合梯度，上下文梯度有闭式聚合（含目标物品自排除项）。
  梯度正确性由 `tests/test_core.py::TestCCRGradients` 的有限差分校验。
* **流行度基线**：只用训练集统计 `count(item)`，避免测试集泄漏；分数对所有用户相同，
  天然高 Coverage 低个性化，用作对照。

---

## 8. 依赖与环境

```
numpy>=1.24
pandas>=2.0
Pillow>=9        # 仅画对比图需要
```

无 `scipy` / `sklearn` / 深度学习框架依赖，所有算法手写，便于课程答辩时逐行解释。
