# 交接说明 · 致数据测评负责人（分工 2）

你好！算法部分（分工 1）已经完成并冻结，下面是**你这边需要的东西**。你不需要重写算法，
只需要在**第二个不同来源的数据集**上跑同一套代码、记录结果、发现异常时带着证据找我对齐。

---

## 0. 一句话任务

> 选一个**与 MovieLens 不同来源**的数据集（推荐 Amazon Review），转成统一 CSV，
> 用我给的命令跑 4 个模型 × 3 个种子，把指标和异常记录下来，和我一起解释/修正。

⚠️ 硬性要求：**MovieLens 100K 和 1M 算同一类，不能当两个数据集**。第一个数据集已经是
MovieLens-100K，所以你必须选**另一个来源**（Amazon / Netflix / 天猫 / 自采数据都可以）。

---

## 1. 我这边已经交付、你直接用的东西

| 内容 | 位置 | 说明 |
|---|---|---|
| 全部算法代码 | `recsys-course/recsys/` | Pop / PMF / BPR / CCR，已冻结，不要改默认超参 |
| 统一实验入口 | `recsys-course/recsys/experiment.py` | 划分、训练、早停、评估、落盘一条龙 |
| 第一数据集结果 | `recsys-course/results/ml100k_relevant/` | 作为对照基准 |
| 划分文件与指纹 | 同上 `split/`、`split.json` | 同一数据集必须复用，保证"同一划分" |
| 报告中的协议说明 | `recsys-course/docs/part1_report.md` §2–3 | 数据预处理、划分、指标定义 |

**你不需要做的事**：写算法、调模型、改评估代码、做网页。
**你需要做的事**：准备第二个数据集 → 跑命令 → 记录/对比 → 异常排查（和我一起）。

---

## 2. 第二个数据集怎么选（建议）

| 候选 | 规模（评分条数） | 建议 |
|---|---|---|
| Amazon Review Data 2014，**Digital Music** 5-core | ~64 万 | ✅ 最推荐，规模适中，纯 Python 约 10–15 分钟/3 seeds |
| Amazon Review Data 2014，**Video Games** 5-core | ~23 万 | ✅ 最快，适合先跑通流程 |
| Amazon Review Data 2014，**Electronics** 5-core | ~170 万 | ⚠️ 约 30–40 分钟/3 seeds，建议先 `--seeds 0` |
| Amazon Review Data 2018/2023 子类 | 更大 | ⚠️ 需先下采样到 5-core，否则纯 Python 跑不动 |
| Netflix Prize | 1 亿 | ❌ 太大，除非做子集采样 |

下载地址（任选镜像）：`https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html`
（2014 版是 `reviews_<Category>.json.gz`，每行一个 JSON，含 `reviewerID`、`asin`、`overall`、`unixReviewTime`）

> 只要满足"来源不同 + 有 user/item/rating"即可，不强制 Amazon。选定后把**数据集名称、领域、
> 原始链接、下载日期**记在回传模板里，报告里要写。

---

## 3. 数据格式（唯一要求）

转成一个 CSV，四列（列名可自定义，但推荐下面这种）：

```csv
user_id,item_id,rating,timestamp
A2SUAM1J3GNN3B,0000013714,5.0,1382486400
A2SUAM1J3GNN3B,0000013714,4.0,1382572800
```

* `user_id`、`item_id`：字符串或整数都可，代码内部会重编号；
* `rating`：数值（1–5、1–10 都行，代码按原值用；CCR 用用户均分做阈值）；
* `timestamp`：整数秒；**没有就留空/删掉这列**，代码会按行号当时间（此时划分退化为"按文件顺序"，
  请尽量提供时间，否则"最后一条 5 分"没有时间意义）。

Amazon JSON → CSV 参考脚本（按需改成你的类别，逐行流式转换，内存友好）：

```python
import gzip, json, csv

src = "reviews_Digital_Music_5.json.gz"   # 换成你下载的文件
dst = "data/amazon_digital_music.csv"
with gzip.open(src, "rt", encoding="utf-8") as fin, open(dst, "w", newline="", encoding="utf-8") as fout:
    w = csv.writer(fout)
    w.writerow(["user_id", "item_id", "rating", "timestamp"])
    for line in fin:
        d = json.loads(line)
        w.writerow([d["reviewerID"], d["asin"], d["overall"], d.get("unixReviewTime", 0)])
```

转完后**先跑自检**（见 §4），确认用户数/物品数/稀疏度正常，再跑正式实验。

---

## 4. 第一步：数据集自检（1 分钟）

```bash
cd recsys-course
python handoff/check_dataset.py --data data/amazon_digital_music.csv
```

它会打印：用户数/物品数/评分数/稀疏度、评分分布、冷用户冷物品比例、预计运行时间，
并给出 `OK / WARN` 结论。把输出贴进回传模板的"数据概况"。

自检**不通过就不要开跑**，先解决：列名对不上、评分是字符串、时间戳缺失、规模过大等。

---

## 5. 第二步：跑实验（复制即用）

```bash
cd recsys-course

# 正式：4 个模型 × 3 个种子
python -m recsys.experiment --data data/amazon_digital_music.csv --out results/amazon_digital_music --seeds 0 1 2

# 数据大/先试跑：只跑 1 个种子，确认流程与耗时
python -m recsys.experiment --data data/amazon_digital_music.csv --out results/amazon_digital_music --seeds 0
```

Windows 下如果 `python` 不在 PATH，把命令里的 `python` 换成你环境里的解释器路径。

**不要改的东西**（否则结果不可比）：

* `recsys/configs.py` 里的默认超参数（Pop/PMF/BPR/CCR）；
* `recsys/metrics.py` 的指标定义；
* `recsys/experiment.py` 的划分逻辑与候选集规则；
* 默认划分 `--split relevant`（每个用户最后一条 5 分记录做测试）。

**可以改的**：`--data`、`--out`、`--seeds`。如果你的数据没有 5 分（比如 1–10 分制），
告诉我，我们一起决定阈值（不要自己偷偷改成 4 分或别的）。

---

## 6. 第三步：回传什么

跑完后把整个 `results/<你的数据集名>/` 目录发我（或打包），必须包含：

```
results/amazon_digital_music/
  split/            train.csv / val.csv / test.csv / split.json   ← 复现的关键
  results.csv       每个模型 × 每个种子的全部指标
  summary.csv       均值±标准差（报告用）
  summary.md        可直接贴进论文的表
  per_user.csv      每个用户的指标（异常排查/配对检验用）
  run_config.json   数据统计、划分指纹、超参、耗时
```

再附一份填好的 **回传模板**（见 `handoff/回传模板.md`），至少包含：

1. 数据集名称/领域/来源链接/下载日期；
2. 数据概况（自检输出）；
3. 与 MovieLens-100K 的横向对比表（模板已给）；
4. **异常记录**：哪个模型/哪个指标不符合预期、你排查了什么、怀疑原因；
5. 你实际执行的完整命令 + 机器配置（CPU/内存）+ 总耗时。

---

## 7. 横向对比怎么做（你的核心产出）

把两个数据集的 `summary.csv` 放在一起，按下面维度写结论：

| 维度 | 要看什么 |
|---|---|
| 算法排序是否一致 | BPR/CCR 是否仍显著优于 Pop？PMF 是否仍低于 Pop？ |
| 绝对水平 | 稀疏度更高的数据集，所有模型是否整体下降？下降幅度是否合理？ |
| 覆盖率/流行度偏置 | 大数据集上 Pop 的 Coverage 是否更低？CCR 是否仍更偏长尾？ |
| 稳定性 | 3 个种子的标准差是否变大？哪个模型最不稳定？ |
| 运行时间 | 规模 × 复杂度是否和理论一致？有没有异常慢的模型？ |

**判断"异常"的经验规则**：

* 某模型 NDCG 比 Pop 还低很多（除 PMF 外）→ 先查数据/划分，不要先改模型；
* 所有模型 NDCG 都接近 0 → 检查测试物品是否几乎都是冷物品、或时间戳/评分列读错；
* CCR 明显低于 BPR 且差距远大于 MovieLens 上的 9% → 可能负样本比例/评分分布差异，记录后找我；
* Pop 的 Coverage 异常高（>50%）→ 检查物品数是否被错误放大（如 item_id 解析错）；
* 某模型训练时间突然翻 10 倍 → 检查稀疏度、物品数、是否误用了全量 Amazon（千万级）。

**发现异常时不要自己改算法**：把 `run_config.json`、命令、日志、异常用户/物品样例发我，
我们一起定位；确认是代码问题后我改，你再复跑。

---

## 8. 时间安排建议

| 步骤 | 预计 |
|---|---|
| 下载 + 转 CSV（Digital Music） | 0.5–1 小时（含下载） |
| 自检 + 1 seed 试跑 | 15 分钟 |
| 正式 3 seeds | 10–20 分钟（Digital Music）/ 30–40 分钟（Electronics） |
| 填对比表 + 异常记录 | 1 小时 |
| 和我对齐异常、必要时复跑 | 0.5–1 小时 |

---

## 9. 常见坑

1. **Amazon 的 `reviewerID`/`asin` 是字符串**：不要转成 int，代码会自己重编号；
2. **同一用户对同一物品可能有多条评论**：代码会自动保留时间最新的一条，不用你手动去重；
3. **评分尺度不是 1–5**：先告诉我，不要自行改阈值；
4. **没有时间戳**：划分会按行号顺序，结论要注明"无时间信息，划分退化为按文件顺序"；
5. **数据太大**：先用 5-core 子集或单类别；纯 Python 的 BPR/CCR 在千万级上不现实；
6. **Windows 控制台中文乱码**：运行时加 `set PYTHONIOENCODING=utf-8`（PowerShell：
   `$env:PYTHONIOENCODING="utf-8"`）；
7. **不要用 MovieLens 1M 冒充第二个数据集**：会被判为同一类数据，直接扣分。

---

## 10. 有疑问时

先看 `docs/part1_report.md` 的 §2（数据与划分）、§3（指标）、§9（复现）；
还解决不了，把下面四项发我，我基本能一次定位：

1. 完整命令；
2. `results/<name>/run_config.json`；
3. 自检脚本输出；
4. 异常现象 + 你认为最可疑的 2–3 个用户/物品样例。
