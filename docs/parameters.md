# 参数快照

本文件记录公开代码中的全部参数默认值，以及论文实验在每个数据集上实际使用的取值。机器可读版本见 `docs/parameter_snapshot.json`，各数据集测试运行的完整配置见 `configs/` 与 `logs/test/*/run_config.json`。

参数默认值的唯一来源是 `core.MatchConfig`、`candidate_opt.CandidateConfig` 与 `graph_check.GraphCheckConfig`（以及 `pipeline.GraphCDPipeline`、`run_graph_cd.py` 的命令行参数）；实际运行的配置由 `run_graph_cd.py` 在运行结束时写入输出目录下的 `run_config.json`。

## 1. 按数据集选取的参数

| 数据集 | prompts | 分割置信度 | 滑窗 | (α, β, γ) | IoU / F1 |
|---|---|---|---|---|---|
| LEVIR-CD test | building | 0.5 | 512 / 512 | (0.4, 0.2, 0.4) | 56.45 / 72.16 |
| WHU-CD test | building | 0.3 | 整图 | (0.1, 0.6, 0.3) | 62.85 / 77.19 |
| CLCD test | water, low vegetation, tree, building, bare land, road, cropland | 0.5 | 整图 | (0.4, 0.2, 0.4) | 32.56 / 49.12 |
| SECOND test（building） | building | 0.5 | 整图 | (0.4, 0.2, 0.4) | 47.9 / 64.8 |
| SECOND test（tree） | tree, forest | 0.5 | 整图 | (0.4, 0.2, 0.4) | 14.0 / 24.6 |
| SECOND test（water） | water, river, pond, sea | 0.5 | 整图 | (0.4, 0.2, 0.4) | 20.6 / 34.2 |
| SECOND test（low vegetation） | low vegetation, grass | 0.5 | 整图 | (0.4, 0.2, 0.4) | 24.9 / 39.9 |
| SECOND test（surface） | the ground, bare land | 0.5 | 整图 | (0.4, 0.2, 0.4) | 33.6 / 50.3 |
| SECOND test（playground） | football court, basketball court, baseball court | 0.5 | 整图 | (0.4, 0.2, 0.4) | 29.7 / 45.8 |

说明：

- 三个相似度权重由 LEVIR-CD 与 WHU-CD 验证集上的 66 组单纯形网格扫描选取（`logs/val/LEVIR_weights_val/weight_sensitivity.csv`、`logs/val/WHU_weights_val/weight_sensitivity.csv`）；SECOND 与 CLCD 沿用 LEVIR-CD 的权重。
- 温度系数 τ=0.05、匹配阈值 θ=0.5 由 LEVIR-CD 验证集扫描选取（`logs/val/sensitivity_figures/iou_grid.csv`），用于全部数据集。
- 分割置信度阈值由 LEVIR-CD 与 WHU-CD 验证集扫描选取（`logs/val/val_conf_scan/summary.csv`）；SECOND 与 CLCD 沿用 LEVIR-CD 的 0.5。
- 每个测试样本集只运行一次；`run_config.json` 中记录的 `metrics` 与论文表 2–4 的数值一致。
- 虚拟节点得分 z=0.5，不参与验证集选取。

验证集扫描结果（分割置信度）：

| 阈值 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 |
|---|---|---|---|---|---|---|
| LEVIR-CD val IoU | 51.93 | 55.46 | 58.32 | 60.49 | 53.67 | 36.83 |
| WHU-CD val IoU | 61.23 | 64.46 | 55.94 | 45.16 | 31.06 | 12.96 |

## 2. 全部数据集相同的固定参数（代码默认值）

### 2.1 匹配参数（`core.MatchConfig`）

| 参数 | 默认值 | 含义 |
|---|---|---|
| feature_weight (α) | 0.4 | 特征相似度权重（按数据集覆盖） |
| position_weight (β) | 0.2 | 位置相似度权重（按数据集覆盖） |
| overlap_weight (γ) | 0.4 | 重叠相似度权重（按数据集覆盖） |
| dynamic_weights | True | 动态权重开关 |
| dynamic_delta | 0.1 | β、γ 之间转移的最大量 |
| dynamic_area_scale (kA) | 4.0 | 面积项分辨尺度 |
| dynamic_aspect_scale (kR) | 2.0 | 形状项分辨尺度 |
| position_norm | object | 位置归一化方式 |
| position_radius_factor (κ) | 1.0 | 等效半径和系数 |
| overlap_mode | conditional | 条件激活的改进重叠度 |
| iou_upper | 0.75 | 条件① 激活上限 |
| containment_lower | 0.85 | 条件② 包含比例下限 |
| area_ratio_lower | 0.5 | 条件③ 面积比下限 |
| matching | sinkhorn | 带虚拟节点的 Sinkhorn |
| temperature (τ) | 0.05 | 温度系数 |
| sinkhorn_iters | 100 | Sinkhorn 迭代次数 |
| use_dustbin (z) | True | 虚拟节点 |
| dustbin_score | 0.5 | 虚拟节点得分 |
| match_threshold (θ) | 0.5 | 匹配概率阈值 |
| assignment | hungarian | Sinkhorn 后的部分一对一分配（`one_to_many` 保留作一对多变体） |
| allow_cross_label | False | 不允许不同提示词节点互相匹配 |
| second_order_weight (λ) | 0.0 | 二阶结构约束权重（0=关闭，退化为原一阶方法） |
| second_order_iters | 3 | 渐进分配轮数 |
| second_order_anneal | True | λ 逐轮线性增大到 λ |
| second_order_scale | 1.0 | 邻域位移尺度倍率 |
| second_order_symmetric | True | 两个时相位移场取平均 |
| second_order_neighbors | 8 | 邻居数 |
| second_order_adjacency_factor | 6.0 | 二阶项邻接条件系数 |
| second_order_center | False | 二阶项是否按行去均值 |

一对多变体与二阶项 λ 的对照结果见论文 3.4.4 节表 5 与 3.5.8 节表 14；两者均通过命令行参数（`--assignment one_to_many`、`--second-order-weight λ`）复现。

### 2.2 候选掩码优化参数（`candidate_opt.CandidateConfig`）

| 参数 | 默认值 | 含义 |
|---|---|---|
| dedup | True | 同一时相去重开关 |
| dbscan | True | DBSCAN 离群候选剔除开关 |
| containment_thresh | 0.8 | 包含比例去重阈值（超过即去重） |
| nms_iou_thresh | 0.6 | 交并比去重阈值（超过即去重） |
| dbscan_eps | 0.3 | DBSCAN 邻域半径 |
| dbscan_min_samples | 3 | DBSCAN 最小样本数（全局候选少于该数时跳过） |
| position_weight | 0.5 | DBSCAN 特征中的质心位置权重 |
| small_area_ratio | 0.2 | 离群候选面积下限（相对非噪声中位数） |
| long_aspect_ratio | 2.5 | 离群候选长宽比上限（倍数） |
| low_compact_ratio | 0.5 | 离群候选紧凑度下限（倍数） |
| keep_score_thresh | 0.8 | 分割置信度不低于该值时不剔除 |

### 2.3 图结构一致性校验参数（`graph_check.GraphCheckConfig`）

| 参数 | 默认值 | 含义 |
|---|---|---|
| relax / cover / noise | True / True / True | 放宽阈值复核、覆盖修正、孤立小目标抑制 |
| adjacency_factor | 6.0 | 邻接条件：质心距离 ≤ 系数 × (r_i + r_j) |
| max_neighbors | 8 | 邻居上限 |
| min_neighbors | 2 | 位移一致所需的最少已匹配邻居数 |
| shift_tolerance | 0.3 | 位移离散度 ≤ 0.3 × 位移幅值中位数 |
| shift_spread_floor | 2.0 | 或位移离散度 ≤ 2 像素 |
| relaxed_ratio | 0.5 | 放宽阈值比例：θ'=max(0.5θ, relaxed_min) |
| relaxed_min | 0.35 | 放宽阈值下限 |
| relaxed_mutual_best | True | 未匹配节点中互为最优 |
| cover_ratio | 0.7 | 覆盖修正的覆盖比例下限 |
| noise_area_ratio | 0.0002 | 孤立小目标面积上限（相对影像面积） |
| noise_small_relative | 0.1 | 或相对同提示词候选面积中位数 |
| noise_score_thresh | 0.7 | 且分割置信度低于该值 |

### 2.4 SAM 3 与流程参数（`pipeline.GraphCDPipeline` / `run_graph_cd.py`）

| 参数 | 默认值 | 含义 |
|---|---|---|
| resolution | 1008 | SAM 3 输入分辨率 |
| confidence_threshold | 0.5 | SAM 3 分割置信度阈值（按数据集覆盖） |
| window_size / window_stride | 0 / 0 | 滑窗边长与步长；0 表示整图 |
| merge_iou / merge_containment | 0.5 / 0.8 | 跨窗口或跨提示词实例合并阈值（仅滑窗路径） |
| merge_prompts | True | 合并为第一个提示词类别 |
| feature_key | backbone_fpn | 对象特征所用 FPN 层（256 维） |
| task_mode | binary | 二值变化检测 |
| binary_keyword_flow | aggregated | 多提示词汇合为单一变化图 |
| 环境 | Python 3.12、PyTorch 2.7.0、CUDA 12.6、RTX 4090 D（24 GB） | 论文实验环境 |
