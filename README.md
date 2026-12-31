# OgmOVCD：融合对象图匹配的开放词汇遥感变化检测

本仓库为论文《融合对象图匹配的开放词汇遥感变化检测方法 OgmOVCD》的公开代码，包含基于 SAM 3 的候选掩码生成、候选掩码优化、跨时相对象图匹配与图结构一致性校验的完整推理流程，以及验证集参数扫描与基线脚本。方法无需训练。

## 目录结构

```
.
├── run_graph_cd.py            # 主程序：SAM 3 候选生成 + 候选掩码优化 + 对象匹配 + 图结构校验
├── run_iou_cd.py              # 基线：SAM 3 候选 + IoU 直接比较
├── run_ablation_group.py      # 验证集 τ × θ 扫描（图 4）
├── run_weight_sensitivity.py  # 验证集 α+β+γ=1 权重网格扫描（图 5）
├── summarize_val_conf.py      # 汇总分割置信度验证集扫描结果（图 6）
├── second_semantic_to_binary.py  # 将 SECOND 语义变化标签拆分为按类别的二值变化数据
├── pipeline.py                # SAM 3 分割、节点构建、候选优化与匹配的串联
├── core.py                    # 相似度、Sinkhorn 部分分配、二阶项与匹配结果
├── candidate_opt.py           # 去重与 DBSCAN 离群候选剔除
├── graph_check.py             # 放宽阈值复核、覆盖修正、孤立小目标抑制
├── second_order.py            # 二阶结构约束（λ>0 时启用）
├── models.py                  # SAM 3 加载与节点数据结构
├── utils_eval.py / visualize_cd.py / plot_utils.py  # 评估与可视化
├── configs/                   # 各数据集测试运行的配置（与 logs/test 一致）
├── docs/parameters.md / docs/parameter_snapshot.json  # 参数快照
└── logs/                      # 论文实验的验证集扫描 CSV 与测试集运行配置/指标
```

## 环境与权重

```bash
pip install -r requirements.txt
```

- 基础模型：SAM 3 官方代码 v0.1.0 与官方权重。将官方代码放在本目录下的 `sam3/`（`pipeline.py` 会从 `./sam3` 导入 `sam3.model.sam3_image_processor`），权重放在 `./sam3/model/sam3.pt`。
- 运行环境：Python 3.12、PyTorch 2.7.0、CUDA 12.6，单张 24 GB 显存的 RTX 4090 D。

## 数据准备

二值变化检测数据的目录结构（`<root>/<mode>/A、B、label`，`mode` 为 train / val / test，A、B 为前后时相影像，label 为二值变化标签）：

```
<data_root>/
├── test/
│   ├── A/
│   ├── B/
│   └── label/
└── val/
    ├── A/
    ├── B/
    └── label/
```

- LEVIR-CD、WHU-CD、CLCD 按各自的官方训练/验证/测试划分放入上述目录，例如 `./data/LEVIR-CD/test/A`、`./data/LEVIR-CD/val/A`。数据集划分沿用官方划分，未作改动。
- SECOND 为语义变化标签，先转换为按类别的二值数据：

```bash
python second_semantic_to_binary.py --second-root ./data/SECOND --split test --output-root ./data/SECOND_binary
```

转换后得到 `./data/SECOND_binary/SECOND_<class>/test/{A,B,label}`，`<class>` 为 water、surface、low_vegetation、tree、building、play_ground。

## 各数据集的执行命令

以下命令中的 `./data/...` 与 `./sam3/model/sam3.pt` 按实际路径修改。相似度权重、分割置信度阈值、滑窗与提示词均已显式写出（与 `configs/` 及 `logs/test/*/run_config.json` 一致）；其余参数取代码默认值（见 `docs/parameters.md`）。运行结束时程序会在 `--output-dir` 下写入 `run_config.json`（含全部参数与测试集指标）。

### LEVIR-CD（test）

```bash
python run_graph_cd.py \
  --data-root ./data/LEVIR-CD --mode test \
  --prompts building --sam3-ckpt ./sam3/model/sam3.pt --device cuda \
  --resolution 1008 --confidence-threshold 0.5 \
  --window-size 512 --window-stride 512 \
  --feature-weight 0.4 --position-weight 0.2 --overlap-weight 0.4 \
  --cache-dir ./cache/LEVIR_test --output-dir ./result/LEVIR --eval
```

### WHU-CD（test）

```bash
python run_graph_cd.py \
  --data-root ./data/WHU-CD --mode test \
  --prompts building --sam3-ckpt ./sam3/model/sam3.pt --device cuda \
  --resolution 1008 --confidence-threshold 0.3 \
  --window-size 0 --window-stride 0 \
  --feature-weight 0.1 --position-weight 0.6 --overlap-weight 0.3 \
  --cache-dir ./cache/WHU_test --output-dir ./result/WHU --eval
```

### CLCD（test）

```bash
python run_graph_cd.py \
  --data-root ./data/CLCD --mode test \
  --prompts "water" "low vegetation" "tree" "building" "bare land" "road" "cropland" \
  --sam3-ckpt ./sam3/model/sam3.pt --device cuda \
  --resolution 1008 --confidence-threshold 0.5 --window-size 0 \
  --feature-weight 0.4 --position-weight 0.2 --overlap-weight 0.4 \
  --cache-dir ./cache/CLCD_test --output-dir ./result/CLCD --eval
```

七个类别提示逐类分割后汇合为同一类别（`--binary-keyword-flow aggregated`，默认），七类变化区域按像素合并为二值变化图。

### SECOND（test，六类分别运行）

```bash
# 建筑物
python run_graph_cd.py --data-root ./data/SECOND_binary/SECOND_building --mode test \
  --prompts building --sam3-ckpt ./sam3/model/sam3.pt --resolution 1008 --confidence-threshold 0.5 \
  --window-size 0 --feature-weight 0.4 --position-weight 0.2 --overlap-weight 0.4 \
  --cache-dir ./cache/SECOND_building_test --output-dir ./result/SECOND/building --eval
# 低矮植被
python run_graph_cd.py --data-root ./data/SECOND_binary/SECOND_low_vegetation --mode test \
  --prompts "low vegetation" grass --sam3-ckpt ./sam3/model/sam3.pt --resolution 1008 --confidence-threshold 0.5 \
  --window-size 0 --feature-weight 0.4 --position-weight 0.2 --overlap-weight 0.4 \
  --cache-dir ./cache/SECOND_low_vegetation_test --output-dir ./result/SECOND/low_vegetation --eval
# 树木
python run_graph_cd.py --data-root ./data/SECOND_binary/SECOND_tree --mode test \
  --prompts tree forest --sam3-ckpt ./sam3/model/sam3.pt --resolution 1008 --confidence-threshold 0.5 \
  --window-size 0 --feature-weight 0.4 --position-weight 0.2 --overlap-weight 0.4 \
  --cache-dir ./cache/SECOND_tree_test --output-dir ./result/SECOND/tree --eval
# 水体
python run_graph_cd.py --data-root ./data/SECOND_binary/SECOND_water --mode test \
  --prompts water river pond sea --sam3-ckpt ./sam3/model/sam3.pt --resolution 1008 --confidence-threshold 0.5 \
  --window-size 0 --feature-weight 0.4 --position-weight 0.2 --overlap-weight 0.4 \
  --cache-dir ./cache/SECOND_water_test --output-dir ./result/SECOND/water --eval
# 非植被地表
python run_graph_cd.py --data-root ./data/SECOND_binary/SECOND_surface --mode test \
  --prompts "the ground" "bare land" --sam3-ckpt ./sam3/model/sam3.pt --resolution 1008 --confidence-threshold 0.5 \
  --window-size 0 --feature-weight 0.4 --position-weight 0.2 --overlap-weight 0.4 \
  --cache-dir ./cache/SECOND_surface_test --output-dir ./result/SECOND/surface --eval
# 游乐场
python run_graph_cd.py --data-root ./data/SECOND_binary/SECOND_play_ground --mode test \
  --prompts "football court" "basketball court" "baseball court" --sam3-ckpt ./sam3/model/sam3.pt --resolution 1008 --confidence-threshold 0.5 \
  --window-size 0 --feature-weight 0.4 --position-weight 0.2 --overlap-weight 0.4 \
  --cache-dir ./cache/SECOND_play_ground_test --output-dir ./result/SECOND/play_ground --eval
```

### 基线（SAM 3 候选 + IoU 直接比较，表 1 的 IoU 基线）

```bash
python run_iou_cd.py \
  --data-root ./data/LEVIR-CD --mode test --prompts building \
  --sam3-ckpt ./sam3/model/sam3.pt --resolution 1008 --confidence-threshold 0.5 \
  --window-size 512 --window-stride 512 --eval
```

WHU-CD 将 `--confidence-threshold` 改为 0.3、`--window-size 0`。

### 两个匹配策略与二阶项（表 5、表 14）

在主命令中加入以下参数即可（其余不变）：

```bash
# Sinkhorn 一对多变体（论文 3.4.4 节）
--assignment one_to_many
# 二阶结构约束，λ 取 0.1 / 0.3 / 0.8（论文 3.5.8 节）
--second-order-weight 0.1
```

## 验证集参数扫描（图 4–6）

```bash
# 图 4：温度 τ × 阈值 θ（LEVIR-CD 验证集）
python run_ablation_group.py --data-root ./data/LEVIR-CD --mode val --prompts building \
  --sam3-ckpt ./sam3/model/sam3.pt --confidence-threshold 0.5 --window-size 512 --window-stride 512 \
  --output-dir ./result/val_sensitivity
# 输出 iou_grid.csv（对应 logs/val/sensitivity_figures/iou_grid.csv）

# 图 5：三个相似度权重（LEVIR-CD 与 WHU-CD 验证集分别运行）
python run_weight_sensitivity.py --data-root ./data/LEVIR-CD --mode val --prompts building \
  --sam3-ckpt ./sam3/model/sam3.pt --confidence-threshold 0.5 --window-size 512 --window-stride 512 \
  --output-dir ./result/weights_val/LEVIR
python run_weight_sensitivity.py --data-root ./data/WHU-CD --mode val --prompts building \
  --sam3-ckpt ./sam3/model/sam3.pt --confidence-threshold 0.3 --window-size 0 \
  --output-dir ./result/weights_val/WHU
# 输出 weight_sensitivity.csv（对应 logs/val/*_weights_val/weight_sensitivity.csv）

# 图 6：SAM 3 分割置信度阈值（0.2–0.7，两个数据集的验证集）
for c in 0.2 0.3 0.4 0.5 0.6 0.7; do
  python run_graph_cd.py --data-root ./data/LEVIR-CD --mode val --prompts building \
    --sam3-ckpt ./sam3/model/sam3.pt --confidence-threshold $c --window-size 512 --window-stride 512 \
    --output-dir ./result/val_conf_scan/LEVIR_c${c/./} --eval
done
# WHU-CD 同理（--window-size 0，目录名 WHU_c<阈值×100>），然后：
python summarize_val_conf.py --root ./result/val_conf_scan --output ./logs/val/val_conf_scan/summary.csv
```

## 日志与配置

- `configs/*.json`：各数据集测试运行的参数与预期指标，由 `logs/test/*/run_config.json` 整理。
- `logs/test/`：论文中每个测试运行的 `run_config.json`，包含命令行参数（`args`）、展开后的 `match_config`、`candidate_config`、`graph_config` 与测试集指标 `metrics`。目录名与数据集的对应：`LEVIR`、`WHU`、`CLCD`、`second/<类别>`。
- `logs/val/`：验证集扫描结果 CSV（权重、τ×θ 网格、分割置信度）。
- 参数默认值与各数据集实际取值见 `docs/parameters.md`；各数据集完整配置条目见 `configs/`。

## 说明

- `--matching` 的可选值见 `core.MATCHING_METHODS`：`sinkhorn`（默认）、`hungarian_dustbin`、`hungarian`、`greedy` 与 `direct`。
- 代码默认的 `assignment` 为 `hungarian`，即 Sinkhorn 概率矩阵上的部分一对一分配（论文全部实验采用）；`one_to_many` 仅作为 3.4.4 节的一对多变体保留。
- `--feature-weight / --position-weight / --overlap-weight` 未显式给出时，程序按 `--dataset` 取默认权重：`levir` 取 (0.4, 0.2, 0.4)，`whu` 取 (0.1, 0.6, 0.3)，`other` 取 (0.4, 0.2, 0.4)；`--dataset auto`（默认）按 `--data-root` 路径中是否含 `levir` 或 `whu` 判断，识别不出时取 (0.4, 0.2, 0.4) 并打印提示。建议按上方命令显式指定，避免路径命名不同造成权重不同。
- SECOND 各类的多个提示词使用同一 SAM 3 模型分别生成候选，候选掩码优化与匹配沿用 `--binary-keyword-flow aggregated` 流程；不同提示词节点在默认配置下不跨标签匹配（`allow_cross_label=False`）。
