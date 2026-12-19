"""Data models for graph-based change detection."""

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class Node:
    """对象图中的一个节点（一个 SAM 3 候选掩码）。"""

    node_id: int                     # 在所属提示词输出中的序号
    time: str                        # "t1" / "t2"
    label: str                       # 生成该掩码的开放词汇提示词
    mask: np.ndarray                 # (H, W) bool，原图尺寸
    score: float                     # SAM 3 置信度
    centroid: Tuple[float, float]    # 质心 (x, y)，像素坐标
    area: int                        # 掩码像素数
    feat: Optional[np.ndarray] = None  # 掩码区域加权平均的 SAM 3 特征向量
