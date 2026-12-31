from __future__ import annotations
import math
from dataclasses import asdict, dataclass, field, replace
from typing import Dict, List, Sequence, Tuple
import cv2
import numpy as np
from models import Node
AREA_SCALE = math.log(4.0)
ELONG_SCALE = 0.5
COMPACT_SCALE = 0.15

@dataclass
class CandidateConfig:
    dedup: bool = True
    dbscan: bool = True
    containment_thresh: float = 0.8
    nms_iou_thresh: float = 0.6
    dbscan_eps: float = 0.3
    dbscan_min_samples: int = 3
    position_weight: float = 0.5
    small_area_ratio: float = 0.2
    long_aspect_ratio: float = 2.5
    low_compact_ratio: float = 0.5
    keep_score_thresh: float = 0.8

    def __post_init__(self) -> None:
        if self.dbscan_eps <= 0:
            raise ValueError('dbscan_eps 必须 > 0')
        if self.dbscan_min_samples < 2:
            raise ValueError('dbscan_min_samples 必须 ≥ 2')
        for name in ('containment_thresh', 'nms_iou_thresh'):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f'{name} 必须在 [0,1] 内')

    def to_dict(self) -> Dict:
        return asdict(self)

@dataclass
class CandidateOutput:
    nodes_a: List[Node]
    nodes_b: List[Node]
    rejected_a: List[Node] = field(default_factory=list)
    rejected_b: List[Node] = field(default_factory=list)
    stats: Dict[str, int] = field(default_factory=dict)

def mask_geometry(mask: np.ndarray) -> Dict[str, float]:
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return {'area': 0.0, 'aspect': 1.0, 'compactness': 1.0}
    y0, y1, x0, x1 = (ys.min(), ys.max() + 1, xs.min(), xs.max() + 1)
    crop = mask[y0:y1, x0:x1]
    padded = np.pad(crop.astype(np.uint8), 1)
    contours, _ = cv2.findContours(padded, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    perimeter = sum((cv2.arcLength(c, True) for c in contours))
    area = float(xs.size)
    compactness = float(4.0 * math.pi * area / perimeter ** 2) if perimeter > 0 else 1.0
    pts = np.column_stack(np.nonzero(padded)[::-1]).astype(np.float32)
    rect = cv2.minAreaRect(pts)
    w, h = rect[1]
    long_side, short_side = (max(w, h), min(w, h))
    aspect = float(long_side / short_side) if short_side > 0 else 1.0
    return {'area': area, 'aspect': min(max(aspect, 1.0), 100.0), 'compactness': min(max(compactness, 0.001), 1.0)}

def node_geometry(node: Node) -> Dict[str, float]:
    geom = getattr(node, 'geom', None)
    if geom is None:
        geom = mask_geometry(node.mask)
        node.geom = geom
    return geom

def dedup_nodes(nodes: Sequence[Node], containment_thresh: float=0.8, iou_thresh: float=0.6) -> Tuple[List[Node], List[Node]]:
    if not nodes:
        return ([], [])
    ordered = sorted(nodes, key=lambda x: x.area, reverse=True)
    boxes = np.array([_bbox(n.mask) for n in ordered], dtype=np.int64) if ordered else np.zeros((0, 4), np.int64)
    keep = [True] * len(ordered)
    for i in range(len(ordered)):
        if not keep[i]:
            continue
        ni = ordered[i]
        for j in range(i + 1, len(ordered)):
            if not keep[j]:
                continue
            y0 = max(boxes[i, 0], boxes[j, 0])
            y1 = min(boxes[i, 1], boxes[j, 1])
            x0 = max(boxes[i, 2], boxes[j, 2])
            x1 = min(boxes[i, 3], boxes[j, 3])
            if y1 <= y0 or x1 <= x0:
                continue
            nj = ordered[j]
            if ni.mask.shape != nj.mask.shape or nj.area == 0:
                continue
            inter = int(np.count_nonzero(ni.mask[y0:y1, x0:x1] & nj.mask[y0:y1, x0:x1]))
            if inter == 0:
                continue
            containment = inter / nj.area
            iou = inter / (ni.area + nj.area - inter)
            if containment > containment_thresh:
                if ni.label == nj.label or ni.score >= nj.score:
                    keep[j] = False
                else:
                    keep[i] = False
                    break
            elif iou > iou_thresh:
                if ni.score >= nj.score:
                    keep[j] = False
                else:
                    keep[i] = False
                    break
    kept = [n for n, k in zip(ordered, keep) if k]
    dropped = [n for n, k in zip(ordered, keep) if not k]
    return (kept, dropped)

def _bbox(mask: np.ndarray) -> Tuple[int, int, int, int]:
    rows = np.flatnonzero(mask.any(axis=1))
    if rows.size == 0:
        return (0, 0, 0, 0)
    cols = np.flatnonzero(mask.any(axis=0))
    return (int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1)

def dbscan_labels(X: np.ndarray, eps: float, min_samples: int) -> Tuple[np.ndarray, np.ndarray]:
    n = len(X)
    labels = np.full(n, -1, dtype=np.int64)
    if n == 0:
        return (labels, np.zeros(0, dtype=bool))
    dist = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2))
    neighbours = [np.flatnonzero(dist[i] <= eps) for i in range(n)]
    core = np.array([len(nb) >= min_samples for nb in neighbours], dtype=bool)
    cluster = 0
    for i in range(n):
        if not core[i] or labels[i] != -1:
            continue
        labels[i] = cluster
        stack = [i]
        while stack:
            k = stack.pop()
            if not core[k]:
                labels[k] = cluster
                continue
            for nb in neighbours[k]:
                if labels[nb] == -1:
                    labels[nb] = cluster
                    stack.append(nb)
        cluster += 1
    return (labels, labels == -1)

def dbscan_features(nodes: Sequence[Node], image_shape: Tuple[int, int], position_weight: float) -> np.ndarray:
    h, w = image_shape
    rows = []
    for node in nodes:
        g = node_geometry(node)
        aspect = g['aspect']
        elong = math.log(max(aspect, 1.0) / 2.5) / ELONG_SCALE
        rows.append([math.log(max(g['area'], 1.0)) / AREA_SCALE, elong, g['compactness'] / COMPACT_SCALE, float(position_weight) * node.centroid[0] / max(w, 1), float(position_weight) * node.centroid[1] / max(h, 1)])
    return np.array(rows, dtype=np.float64).reshape(len(nodes), 5)

def dbscan_refine(group_a: Sequence[Node], group_b: Sequence[Node], image_shape: Tuple[int, int], cfg: CandidateConfig) -> Tuple[List[Node], List[Node], List[Node], List[Node], Dict[str, int]]:
    nodes = list(group_a) + list(group_b)
    stats = {'dbscan_skipped': 0, 'dbscan_outliers': 0, 'dbscan_removed': 0}
    if len(nodes) < cfg.dbscan_min_samples:
        stats['dbscan_skipped'] += len(nodes)
        for n in nodes:
            n.outlier = False
        return (list(group_a), list(group_b), [], [], stats)
    X = dbscan_features(nodes, image_shape, cfg.position_weight)
    labels, noise = dbscan_labels(X, cfg.dbscan_eps, cfg.dbscan_min_samples)
    for n, is_noise in zip(nodes, noise):
        n.outlier = bool(is_noise)
    stats['dbscan_outliers'] += int(noise.sum())
    geo = [node_geometry(n) for n in nodes]
    ref_idx = [k for k in range(len(nodes)) if not noise[k]]
    if ref_idx:
        ref_area = float(np.median([geo[k]['area'] for k in ref_idx]))
        ref_aspect = float(np.median([geo[k]['aspect'] for k in ref_idx]))
        ref_compact = float(np.median([geo[k]['compactness'] for k in ref_idx]))
    else:
        ref_area = ref_aspect = ref_compact = float('nan')
    remove = np.zeros(len(nodes), dtype=bool)
    for k in range(len(nodes)):
        if not noise[k] or not np.isfinite(ref_area):
            continue
        if nodes[k].score >= cfg.keep_score_thresh:
            continue
        g = geo[k]
        anomalous = g['area'] < cfg.small_area_ratio * ref_area or g['aspect'] > cfg.long_aspect_ratio * ref_aspect or g['compactness'] < cfg.low_compact_ratio * ref_compact
        if anomalous:
            remove[k] = True
    stats['dbscan_removed'] += int(remove.sum())
    kept_a = [n for k, n in enumerate(group_a) if not remove[k]]
    kept_b = [n for k, n in enumerate(group_b) if not remove[k + len(group_a)]]
    rej_a = [n for k, n in enumerate(group_a) if remove[k]]
    rej_b = [n for k, n in enumerate(group_b) if remove[k + len(group_a)]]
    return (kept_a, kept_b, rej_a, rej_b, stats)

def optimize_candidates(nodes_a_raw: Sequence[Node], nodes_b_raw: Sequence[Node], image_shape: Tuple[int, int], cfg: CandidateConfig) -> CandidateOutput:
    rejected_a: List[Node] = []
    rejected_b: List[Node] = []
    stats = {'dedup_removed': 0, 'dbscan_skipped': 0, 'dbscan_outliers': 0, 'dbscan_removed': 0}
    nodes_a, nodes_b = (list(nodes_a_raw), list(nodes_b_raw))
    if cfg.dedup:
        nodes_a, dropped_a = dedup_nodes(nodes_a, cfg.containment_thresh, cfg.nms_iou_thresh)
        nodes_b, dropped_b = dedup_nodes(nodes_b, cfg.containment_thresh, cfg.nms_iou_thresh)
        for n in dropped_a + dropped_b:
            n.reject_reason = 'dedup'
        rejected_a.extend(dropped_a)
        rejected_b.extend(dropped_b)
        stats['dedup_removed'] += len(dropped_a) + len(dropped_b)
    if cfg.dbscan:
        for label in list(dict.fromkeys([n.label for n in nodes_a] + [n.label for n in nodes_b])):
            ga = [n for n in nodes_a if n.label == label]
            gb = [n for n in nodes_b if n.label == label]
            if not ga and (not gb):
                continue
            kept_a, kept_b, rej_a, rej_b, sub = dbscan_refine(ga, gb, image_shape, cfg)
            nodes_a = [n for n in nodes_a if n.label != label] + kept_a
            nodes_b = [n for n in nodes_b if n.label != label] + kept_b
            for n in rej_a + rej_b:
                n.reject_reason = 'dbscan'
            rejected_a.extend(rej_a)
            rejected_b.extend(rej_b)
            for k, v in sub.items():
                stats[k] = stats.get(k, 0) + v
    else:
        for n in nodes_a + nodes_b:
            n.outlier = False
    nodes_a = sorted(nodes_a, key=lambda n: n.area, reverse=True)
    nodes_b = sorted(nodes_b, key=lambda n: n.area, reverse=True)
    return CandidateOutput(nodes_a, nodes_b, rejected_a, rejected_b, stats)

def with_modules(cfg: CandidateConfig, dedup: bool=False, dbscan: bool=False) -> CandidateConfig:
    return replace(cfg, dedup=dedup, dbscan=dbscan)
