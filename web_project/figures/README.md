# 可视化图表说明（对应报告 Data Visualization 章节）

由 `backend/scripts/visualize.py` 生成，`metrics.json` 为离线评估指标原值。
复现：`cd backend && uv run python scripts/visualize.py`（需要 `.env` 里的 `FUNREC_RAW_DATA_PATH` / `FUNREC_PROCESSED_DATA_PATH` 指向本机数据；模型取自 `deployed_models/`）。

## Data visualization for the data（报告：Data Visualization → data）

| 文件 | 内容 | 关键数字 |
|---|---|---|
| `data_01_rating_distribution.png` | 评分值分布（2/4/6/8/10，对应 1–5 星）+ 每电影平均分分布 | 1,000,209 条评分 · 6,040 用户 · 3,883 电影；均值 7.16；8 分和 10 分占 34.9% + 22.6% |
| `data_02_user_activity_longtail.png` | 用户活跃度长尾（log-log 秩-频图） | Top 10% 用户贡献 38.1% 评分；后 50% 仅 14.6%；中位数 96 条/人，最少 20，最多 2,314 |
| `data_03_genre_distribution.png` | 电影类型分布（多标签展开） | Drama 1,603、Comedy 1,200、Action 503、Thriller 492…（共 18 类） |
| `data_04_release_year.png` | 上映年份直方图 + 5 年滑动平均 | 中位年份 1994，范围 1918–2004，峰值 1995（348 部） |
| `data_05_sequence_length.png` | 每用户交互数分布；10-item 输入窗口对用户历史的历史覆盖率 | 覆盖率中位数仅 **10.5%**（固定 10 长度窗口只能看到用户历史的一小部分） |

## Data visualization for the model（报告：Data Visualization → model）

| 文件 | 内容 | 关键数字 |
|---|---|---|
| `model_01_youtubednn_architecture.png` | YoutubeDNN 双塔结构图（用户塔：5 个稀疏特征 + 历史序列 mean pooling → Dense 64→32 → L2 → 16-d；物品塔：movie_id → 16-d → L2；Sampled Softmax, 20 negatives） | emb_dim 16，DNN [64, 32]，batch 128，3 epochs，lr 1e-3 |
| `model_02_deepfm_architecture.png` | DeepFM 结构图（9 个稀疏字段共享 16-d embedding → FM 一阶 + 二阶 + DNN 128→64→32 → concat → sigmoid） | 1.87M 训练 / 0.47M 测试样本；正样本 = rating ≥ 用户均值 − 1；负样本 1 困难 + 2 随机 |
| `model_03_model_capacity.png` | 两个模型的参数量构成 + 9 个特征字段的词表大小 | YoutubeDNN 用户塔 **224,512** 参数（embedding 214,672 + dense 9,840）；DeepFM **258,567** 参数（embedding 216,128 + linear 13,508 + dense 28,931）；最大词表 user_id 6,041、movie_id 3,884、zip_code 3,440 |

## Data visualization for the results（报告：Data Visualization → results）

| 文件 | 内容 | 关键数字（`metrics.json`） |
|---|---|---|
| `results_01_retrieval_metrics.png` | YoutubeDNN vs 热门基线：HR@K / NDCG@K（K=5/10/20/50），留一法全库排序，6,040 用户 × 3,883 物品 | YoutubeDNN HR@10 **0.55%**、NDCG@10 0.27%、coverage@10 8.5%；热门基线 HR@10 1.23%、coverage@10 0.26%；随机 HR@10 ≈ 0.26% ⚠️ 模型弱于热门基线 |
| `results_02_deepfm_ranking.png` | DeepFM 预测 CTR 在正/负样本上的分布 + AUC / gAUC / accuracy | AUC **0.836**、gAUC **0.848**、accuracy 0.780（467,712 条测试样本，正样本率 30.1%） |
| `results_03_retrieval_by_activity.png` | 按用户活跃度四分位的 HR@10 / NDCG@10（含热门基线） | Q1（20–44 条）0.0066 → Q4（209–2,314 条）0.0040；热门基线 Q1 0.021、Q4 0.0047 |
| `results_04_recommendation_examples.png` | 两个样例用户（最活跃 vs 中位活跃）经「YoutubeDNN 召回 top-100 → DeepFM 精排」后的 Top-8 及 CTR / 余弦分 | 示例展示用，非评估指标 |

> ⚠️ **解读提示**：召回模型（YoutubeDNN，3 epochs / emb_dim 16）在离线评估中明显欠拟合：全库召回 HR@10 0.55% 仅略高于随机（0.26%），低于热门基线（1.23%）。线上推荐质量实际主要由多路召回融合（I2I 相似、热门/偏好类型）与 DeepFM 精排（AUC 0.836）承担。
> 报告中建议把这一点写进 **Challenges / Limitations**（例如：sampled softmax + 3 epochs + 16 维导致 item embedding 坍缩，可通过增大 emb_dim、延长训练、增加 hard negative、改用 in-batch negative 或对比学习损失改进）。
