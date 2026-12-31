from __future__ import annotations
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from models import Node
_INVALID_LOG_SCORE = -1000000000.0
OVERLAP_MODES = ('conditional', 'iou', 'max')
POSITION_NORMS = ('object', 'diag')
MATCHING_METHODS = ('sinkhorn', 'direct', 'greedy', 'hungarian', 'hungarian_dustbin')
ASSIGNMENTS = ('greedy', 'hungarian', 'mutual', 'one_to_many')

@dataclass
class MatchConfig:
    feature_weight: float = 0.4
    position_weight: float = 0.2
    overlap_weight: float = 0.4
    dynamic_weights: bool = True
    dynamic_delta: float = 0.1
    dynamic_area_scale: float = 4.0
    dynamic_aspect_scale: float = 2.0
    position_norm: str = 'object'
    position_radius_factor: float = 1.0
    overlap_mode: str = 'conditional'
    iou_upper: float = 0.75
    containment_lower: float = 0.85
    area_ratio_lower: float = 0.5
    matching: str = 'sinkhorn'
    temperature: float = 0.05
    sinkhorn_iters: int = 100
    use_dustbin: bool = True
    dustbin_score: float = 0.5
    second_order_weight: float = 0.0
    second_order_iters: int = 3
    second_order_anneal: bool = True
    second_order_scale: float = 1.0
    second_order_symmetric: bool = True
    second_order_neighbors: int = 8
    second_order_adjacency_factor: float = 6.0
    second_order_center: bool = False
    match_threshold: float = 0.5
    assignment: str = 'hungarian'
    allow_cross_label: bool = False

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.overlap_mode not in OVERLAP_MODES:
            raise ValueError(f'overlap_mode 必须是 {OVERLAP_MODES} 之一，收到 {self.overlap_mode!r}')
        if self.matching not in MATCHING_METHODS:
            raise ValueError(f'matching 必须是 {MATCHING_METHODS} 之一，收到 {self.matching!r}')
        if self.assignment not in ASSIGNMENTS:
            raise ValueError(f'assignment 必须是 {ASSIGNMENTS} 之一，收到 {self.assignment!r}')
        if self.position_norm not in POSITION_NORMS:
            raise ValueError(f'position_norm 必须是 {POSITION_NORMS} 之一，收到 {self.position_norm!r}')
        if self.position_radius_factor <= 0:
            raise ValueError('position_radius_factor 必须 > 0')
        if self.dynamic_delta < 0:
            raise ValueError('dynamic_delta 必须 ≥ 0')
        if self.dynamic_area_scale <= 1 or self.dynamic_aspect_scale <= 1:
            raise ValueError('dynamic_area_scale / dynamic_aspect_scale 必须 > 1')
        weights = (self.feature_weight, self.position_weight, self.overlap_weight)
        if min(weights) < 0 or sum(weights) <= 0:
            raise ValueError(f'三要素权重必须非负且不全为 0，收到 {weights}')
        if self.temperature <= 0:
            raise ValueError('temperature 必须 > 0')
        if self.sinkhorn_iters < 1:
            raise ValueError('sinkhorn_iters 必须 ≥ 1')
        for name in ('iou_upper', 'containment_lower', 'area_ratio_lower', 'match_threshold'):
            v = getattr(self, name)
            if not 0.0 <= v <= 1.0:
                raise ValueError(f'{name} 必须在 [0,1] 内，收到 {v}')
        if self.second_order_weight < 0:
            raise ValueError('second_order_weight 必须 ≥ 0')
        if self.second_order_iters < 1:
            raise ValueError('second_order_iters 必须 ≥ 1')
        if self.second_order_scale <= 0:
            raise ValueError('second_order_scale 必须 > 0')
        if self.second_order_neighbors < 1 or self.second_order_adjacency_factor <= 0:
            raise ValueError('second_order_neighbors / second_order_adjacency_factor 必须为正')

    @property
    def weight_sum(self) -> float:
        return self.feature_weight + self.position_weight + self.overlap_weight

    @property
    def effective_dynamic_delta(self) -> float:
        if not self.dynamic_weights:
            return 0.0
        return float(min(self.dynamic_delta, self.position_weight, self.overlap_weight))

    def to_dict(self) -> Dict:
        return asdict(self)

@dataclass
class MatchResult:
    S: np.ndarray
    P: np.ndarray
    pairs: List[Tuple[int, int]]
    matched_a: np.ndarray
    matched_b: np.ndarray
    components: Dict[str, np.ndarray] = field(default_factory=dict)
    unmatched_prob_a: Optional[np.ndarray] = None
    unmatched_prob_b: Optional[np.ndarray] = None
    state_a: Optional[np.ndarray] = None
    state_b: Optional[np.ndarray] = None
    recovered: List[Tuple[int, int]] = field(default_factory=list)
    stats: Dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.state_a is None:
            self.state_a = np.array(['matched' if m else 'changed' for m in self.matched_a], dtype=object)
        if self.state_b is None:
            self.state_b = np.array(['matched' if m else 'changed' for m in self.matched_b], dtype=object)

    @property
    def changed_a(self) -> np.ndarray:
        return np.array([str(x) == 'changed' for x in self.state_a], dtype=bool)

    @property
    def changed_b(self) -> np.ndarray:
        return np.array([str(x) == 'changed' for x in self.state_b], dtype=bool)

def mask_bbox(mask: np.ndarray) -> Tuple[int, int, int, int]:
    rows = np.flatnonzero(mask.any(axis=1))
    if rows.size == 0:
        return (0, 0, 0, 0)
    cols = np.flatnonzero(mask.any(axis=0))
    return (int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1)

def mask_bboxes(nodes: Sequence[Node]) -> np.ndarray:
    if not nodes:
        return np.zeros((0, 4), dtype=np.int64)
    return np.array([mask_bbox(n.mask) for n in nodes], dtype=np.int64)

def infer_image_shape(nodes_a: Sequence[Node], nodes_b: Sequence[Node], image_shape: Optional[Tuple[int, int]]=None) -> Tuple[int, int]:
    if image_shape is not None:
        return (int(image_shape[0]), int(image_shape[1]))
    for n in list(nodes_a) + list(nodes_b):
        if n.mask is not None:
            return (int(n.mask.shape[0]), int(n.mask.shape[1]))
    raise ValueError('无法推断影像尺寸：既没有传入 image_shape，也没有任何节点掩码')

def overlap_statistics(nodes_a: Sequence[Node], nodes_b: Sequence[Node]) -> Dict[str, np.ndarray]:
    n, m = (len(nodes_a), len(nodes_b))
    inter = np.zeros((n, m), dtype=np.float64)
    if n and m:
        ba, bb = (mask_bboxes(nodes_a), mask_bboxes(nodes_b))
        y0 = np.maximum(ba[:, None, 0], bb[None, :, 0])
        y1 = np.minimum(ba[:, None, 1], bb[None, :, 1])
        x0 = np.maximum(ba[:, None, 2], bb[None, :, 2])
        x1 = np.minimum(ba[:, None, 3], bb[None, :, 3])
        candidate = (y1 > y0) & (x1 > x0)
        for i, j in zip(*np.nonzero(candidate)):
            ma, mb = (nodes_a[i].mask, nodes_b[j].mask)
            if ma.shape != mb.shape:
                continue
            sl = (slice(y0[i, j], y1[i, j]), slice(x0[i, j], x1[i, j]))
            inter[i, j] = np.count_nonzero(ma[sl] & mb[sl])
    area_a = np.array([float(x.area) for x in nodes_a], dtype=np.float64).reshape(n, 1)
    area_b = np.array([float(x.area) for x in nodes_b], dtype=np.float64).reshape(1, m)
    union = area_a + area_b - inter
    zeros = np.zeros((n, m), dtype=np.float64)
    iou = np.divide(inter, union, out=zeros.copy(), where=union > 0)
    c_ab = np.divide(inter, np.broadcast_to(area_a, (n, m)), out=zeros.copy(), where=area_a > 0)
    c_ba = np.divide(inter, np.broadcast_to(area_b, (n, m)), out=zeros.copy(), where=area_b > 0)
    a_min = np.minimum(area_a, area_b)
    a_max = np.maximum(area_a, area_b)
    area_ratio = np.divide(a_min, a_max, out=zeros.copy(), where=a_max > 0)
    return {'inter': inter, 'iou': iou, 'c_ab': c_ab, 'c_ba': c_ba, 'area_ratio': area_ratio}

def feature_similarity(nodes_a: Sequence[Node], nodes_b: Sequence[Node]) -> np.ndarray:
    n, m = (len(nodes_a), len(nodes_b))
    feats = [x.feat for x in list(nodes_a) + list(nodes_b) if x.feat is not None]
    if n == 0 or m == 0 or (not feats):
        return np.zeros((n, m), dtype=np.float64)
    dim = int(np.asarray(feats[0]).reshape(-1).shape[0])

    def _stack(nodes: Sequence[Node]) -> np.ndarray:
        out = np.zeros((len(nodes), dim), dtype=np.float64)
        for k, x in enumerate(nodes):
            if x.feat is not None:
                v = np.asarray(x.feat, dtype=np.float64).reshape(-1)
                norm = np.linalg.norm(v)
                if norm > 0:
                    out[k] = v / norm
        return out
    return np.clip(_stack(nodes_a) @ _stack(nodes_b).T, 0.0, 1.0)

def position_similarity(nodes_a: Sequence[Node], nodes_b: Sequence[Node], image_shape: Tuple[int, int], norm: str='object', radius_factor: float=1.0) -> np.ndarray:
    n, m = (len(nodes_a), len(nodes_b))
    if n == 0 or m == 0:
        return np.zeros((n, m), dtype=np.float64)
    ca = np.array([x.centroid for x in nodes_a], dtype=np.float64)
    cb = np.array([x.centroid for x in nodes_b], dtype=np.float64)
    d = np.sqrt(((ca[:, None, :] - cb[None, :, :]) ** 2).sum(axis=2))
    if norm == 'diag':
        h, w = image_shape
        scale = np.full((n, m), max(float(np.hypot(h, w)), 1e-08))
    elif norm == 'object':
        ra = np.sqrt(np.maximum([float(x.area) for x in nodes_a], 1.0) / np.pi)
        rb = np.sqrt(np.maximum([float(x.area) for x in nodes_b], 1.0) / np.pi)
        scale = float(radius_factor) * (ra[:, None] + rb[None, :])
    else:
        raise ValueError(f'未知位置归一化方式 {norm!r}')
    return np.clip(1.0 - d / scale, 0.0, 1.0)

def overlap_similarity(stats: Dict[str, np.ndarray], cfg: MatchConfig) -> Tuple[np.ndarray, np.ndarray]:
    iou = stats['iou']
    improved = np.maximum(stats['c_ab'], stats['c_ba'])
    if cfg.overlap_mode == 'iou':
        return (iou, np.zeros_like(iou, dtype=bool))
    if cfg.overlap_mode == 'max':
        return (np.maximum(iou, improved), improved > iou)
    activated = (iou < cfg.iou_upper) & (improved >= cfg.containment_lower) & (stats['area_ratio'] >= cfg.area_ratio_lower)
    return (np.where(activated, improved, iou), activated)

def shape_reliability(nodes_a: Sequence[Node], nodes_b: Sequence[Node], cfg: MatchConfig) -> Tuple[np.ndarray, np.ndarray]:
    from candidate_opt import node_geometry
    nodes = list(nodes_a) + list(nodes_b)
    t = np.zeros(len(nodes), dtype=np.float64)
    if not nodes:
        return (t[:0], t[:0])
    geo = [node_geometry(x) for x in nodes]
    area = np.array([max(g['area'], 1.0) for g in geo], dtype=np.float64)
    aspect = np.array([max(g['aspect'], 1.0) for g in geo], dtype=np.float64)
    ln_ka, ln_kr = (np.log(cfg.dynamic_area_scale), np.log(cfg.dynamic_aspect_scale))
    labels = [x.label for x in nodes]
    for label in dict.fromkeys(labels):
        idx = np.array([k for k, lab in enumerate(labels) if lab == label])
        ref = np.array([k for k in idx if not getattr(nodes[k], 'outlier', False)])
        if ref.size == 0:
            ref = idx
        a = np.log(area[idx] / np.median(area[ref])) / ln_ka
        e = np.log(aspect[idx] / np.median(aspect[ref])) / ln_kr
        t[idx] = np.clip(a - np.maximum(e, 0.0), -1.0, 1.0)
    return (t[:len(nodes_a)], t[len(nodes_a):])

def pair_weights(components: Dict[str, np.ndarray], cfg: MatchConfig) -> Tuple[float, object, object]:
    delta = cfg.effective_dynamic_delta
    if delta <= 0 or 'shape_t' not in components:
        return (cfg.feature_weight, cfg.position_weight, cfg.overlap_weight)
    T = components['shape_t']
    return (cfg.feature_weight, cfg.position_weight - delta * T, cfg.overlap_weight + delta * T)

def similarity_components(nodes_a: Sequence[Node], nodes_b: Sequence[Node], image_shape: Tuple[int, int], cfg: MatchConfig) -> Dict[str, np.ndarray]:
    s_feat = feature_similarity(nodes_a, nodes_b)
    s_pos = position_similarity(nodes_a, nodes_b, image_shape, cfg.position_norm, cfg.position_radius_factor)
    stats = overlap_statistics(nodes_a, nodes_b)
    s_overlap, activated = overlap_similarity(stats, cfg)
    components = {'feat': s_feat, 'pos': s_pos, 'iou': stats['iou'], 'containment': np.maximum(stats['c_ab'], stats['c_ba']), 'area_ratio': stats['area_ratio'], 'overlap': s_overlap, 'overlap_activated': activated}
    if cfg.dynamic_weights:
        t_a, t_b = shape_reliability(nodes_a, nodes_b, cfg)
        components['shape_t'] = 0.5 * (t_a[:, None] + t_b[None, :])
    return components

def combine_similarity(components: Dict[str, np.ndarray], cfg: MatchConfig) -> np.ndarray:
    alpha, beta, gamma = pair_weights(components, cfg)
    return alpha * components['feat'] + beta * components['pos'] + gamma * components['overlap']

def compute_similarity(nodes_a: Sequence[Node], nodes_b: Sequence[Node], image_shape: Tuple[int, int], cfg: MatchConfig) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    components = similarity_components(nodes_a, nodes_b, image_shape, cfg)
    S = combine_similarity(components, cfg)
    if 'shape_t' in components and cfg.effective_dynamic_delta > 0:
        _, beta, gamma = pair_weights(components, cfg)
        components['beta'], components['gamma'] = (beta, gamma)
    return (S, components)

def valid_pairs(nodes_a: Sequence[Node], nodes_b: Sequence[Node], cfg: MatchConfig) -> np.ndarray:
    n, m = (len(nodes_a), len(nodes_b))
    if cfg.allow_cross_label or n == 0 or m == 0:
        return np.ones((n, m), dtype=bool)
    la = np.array([x.label for x in nodes_a], dtype=object)
    lb = np.array([x.label for x in nodes_b], dtype=object)
    return la[:, None] == lb[None, :]

def _logsumexp(x: np.ndarray, axis: int) -> np.ndarray:
    mx = np.max(x, axis=axis, keepdims=True)
    mx = np.where(np.isfinite(mx), mx, 0.0)
    return np.squeeze(mx, axis=axis) + np.log(np.sum(np.exp(x - mx), axis=axis))

def sinkhorn_with_dustbin(log_scores: np.ndarray, log_dustbin: float, iters: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n, m = log_scores.shape
    Z = np.full((n + 1, m + 1), float(log_dustbin), dtype=np.float64)
    Z[:n, :m] = log_scores
    norm = -np.log(n + m)
    log_mu = np.concatenate([np.full(n, norm), [np.log(m) + norm]])
    log_nu = np.concatenate([np.full(m, norm), [np.log(n) + norm]])
    u = np.zeros(n + 1)
    v = np.zeros(m + 1)
    for _ in range(iters):
        u = log_mu - _logsumexp(Z + v[None, :], axis=1)
        v = log_nu - _logsumexp(Z + u[:, None], axis=0)
    P = np.exp(Z + u[:, None] + v[None, :] - norm)
    return (P[:n, :m], P[:n, m], P[n, :m])

def sinkhorn_plain(log_scores: np.ndarray, iters: int) -> np.ndarray:
    L = log_scores.astype(np.float64).copy()
    for _ in range(iters):
        L = L - _logsumexp(L, axis=1)[:, None]
        L = L - _logsumexp(L, axis=0)[None, :]
    return np.exp(L)

def match_probability(S: np.ndarray, valid: np.ndarray, cfg: MatchConfig) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    n, m = S.shape
    if n == 0 or m == 0:
        return (np.zeros((n, m)), np.ones(n), np.ones(m))
    if cfg.matching != 'sinkhorn':
        return (np.where(valid, S, 0.0), None, None)
    log_scores = np.where(valid, S / cfg.temperature, _INVALID_LOG_SCORE)
    if cfg.use_dustbin:
        P, pa, pb = sinkhorn_with_dustbin(log_scores, cfg.dustbin_score / cfg.temperature, cfg.sinkhorn_iters)
        return (np.where(valid, P, 0.0), pa, pb)
    return (np.where(valid, sinkhorn_plain(log_scores, cfg.sinkhorn_iters), 0.0), None, None)

def assign(P: np.ndarray, valid: np.ndarray, threshold: float, method: str='greedy') -> Tuple[List[Tuple[int, int]], np.ndarray, np.ndarray]:
    n, m = P.shape
    matched_a = np.zeros(n, dtype=bool)
    matched_b = np.zeros(m, dtype=bool)
    pairs: List[Tuple[int, int]] = []
    if n == 0 or m == 0:
        return (pairs, matched_a, matched_b)
    ok = valid & (P >= threshold)
    if not ok.any():
        return (pairs, matched_a, matched_b)
    if method == 'greedy':
        flat = np.flatnonzero(ok)
        order = flat[np.argsort(-P.ravel()[flat], kind='stable')]
        for idx in order:
            i, j = divmod(int(idx), m)
            if matched_a[i] or matched_b[j]:
                continue
            matched_a[i] = matched_b[j] = True
            pairs.append((i, j))
    elif method == 'hungarian':
        from scipy.optimize import linear_sum_assignment
        benefit = np.where(ok, P, 0.0)
        rows, cols = linear_sum_assignment(benefit, maximize=True)
        for i, j in zip(rows, cols):
            if ok[i, j]:
                matched_a[i] = matched_b[j] = True
                pairs.append((int(i), int(j)))
        pairs.sort(key=lambda t: -P[t])
    elif method == 'mutual':
        Pm = np.where(valid, P, -1.0)
        best_j = Pm.argmax(axis=1)
        best_i = Pm.argmax(axis=0)
        for i in range(n):
            j = int(best_j[i])
            if best_i[j] == i and ok[i, j]:
                matched_a[i] = matched_b[j] = True
                pairs.append((i, j))
        pairs.sort(key=lambda t: -P[t])
    else:
        raise ValueError(f'未知分配方式 {method!r}')
    return (pairs, matched_a, matched_b)

def assign_hungarian_dustbin(S: np.ndarray, valid: np.ndarray, threshold: float, dustbin_score: float) -> Tuple[List[Tuple[int, int]], np.ndarray, np.ndarray]:
    n, m = S.shape
    matched_a = np.zeros(n, dtype=bool)
    matched_b = np.zeros(m, dtype=bool)
    pairs: List[Tuple[int, int]] = []
    if n == 0 or m == 0:
        return (pairs, matched_a, matched_b)
    neg = -1000000000.0
    size = n + m
    A = np.zeros((size, size), dtype=np.float64)
    A[:n, :m] = np.where(valid, S - dustbin_score, neg)
    for i in range(n):
        A[i, m + i] = 0.0
    for j in range(m):
        A[n + j, j] = 0.0
    from scipy.optimize import linear_sum_assignment
    rows, cols = linear_sum_assignment(A, maximize=True)
    for i, j in zip(rows, cols):
        if i < n and j < m and valid[i, j] and (S[i, j] >= threshold):
            matched_a[i] = matched_b[j] = True
            pairs.append((int(i), int(j)))
    pairs.sort(key=lambda t: -S[t])
    return (pairs, matched_a, matched_b)

def assign_direct(S: np.ndarray, valid: np.ndarray, threshold: float) -> Tuple[List[Tuple[int, int]], np.ndarray, np.ndarray]:
    n, m = S.shape
    matched_a = np.zeros(n, dtype=bool)
    matched_b = np.zeros(m, dtype=bool)
    pairs: List[Tuple[int, int]] = []
    if n == 0 or m == 0:
        return (pairs, matched_a, matched_b)
    Sm = np.where(valid, S, -np.inf)
    seen = set()
    best_j = Sm.argmax(axis=1)
    for i in range(n):
        j = int(best_j[i])
        if np.isfinite(Sm[i, j]) and Sm[i, j] >= threshold:
            matched_a[i] = matched_b[j] = True
            if (i, j) not in seen:
                seen.add((i, j))
                pairs.append((i, j))
    best_i = Sm.argmax(axis=0)
    for j in range(m):
        i = int(best_i[j])
        if np.isfinite(Sm[i, j]) and Sm[i, j] >= threshold:
            matched_a[i] = matched_b[j] = True
            if (i, j) not in seen:
                seen.add((i, j))
                pairs.append((i, j))
    pairs.sort(key=lambda t: -S[t])
    return (pairs, matched_a, matched_b)

def result_from_probability(S: np.ndarray, P: np.ndarray, valid: np.ndarray, cfg: MatchConfig, components: Optional[Dict[str, np.ndarray]]=None, unmatched_prob_a: Optional[np.ndarray]=None, unmatched_prob_b: Optional[np.ndarray]=None) -> MatchResult:
    method = cfg.matching
    if method == 'sinkhorn':
        if cfg.assignment == 'one_to_many':
            pairs, matched_a, matched_b = assign_direct(P, valid, cfg.match_threshold)
        else:
            pairs, matched_a, matched_b = assign(P, valid, cfg.match_threshold, cfg.assignment)
    elif method == 'direct':
        pairs, matched_a, matched_b = assign_direct(P, valid, cfg.match_threshold)
    elif method in ('greedy', 'hungarian'):
        pairs, matched_a, matched_b = assign(P, valid, cfg.match_threshold, method)
    elif method == 'hungarian_dustbin':
        pairs, matched_a, matched_b = assign_hungarian_dustbin(P, valid, cfg.match_threshold, cfg.dustbin_score)
    else:
        raise ValueError(f'未知匹配方法 {method!r}')
    return MatchResult(S, P, pairs, matched_a, matched_b, components or {}, unmatched_prob_a, unmatched_prob_b)

def _progressive_second_order(nodes_a: Sequence[Node], nodes_b: Sequence[Node], S: np.ndarray, valid: np.ndarray, cfg: MatchConfig, components: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    from second_order import neighbour_lists, relative_shift_consistency
    components['first_order'] = np.asarray(S, dtype=np.float64).copy()
    adj_a = neighbour_lists(nodes_a, cfg.second_order_adjacency_factor, cfg.second_order_neighbors)
    adj_b = neighbour_lists(nodes_b, cfg.second_order_adjacency_factor, cfg.second_order_neighbors)
    T = int(cfg.second_order_iters)
    P, pa, pb = match_probability(S, valid, cfg)
    R = np.zeros_like(S, dtype=np.float64)
    S_eff = np.asarray(S, dtype=np.float64)
    for t in range(T):
        R = relative_shift_consistency(nodes_a, nodes_b, P, adj_a, adj_b, scale=cfg.second_order_scale, symmetric=cfg.second_order_symmetric, adjacency_factor=cfg.second_order_adjacency_factor, max_neighbors=cfg.second_order_neighbors)
        lam = cfg.second_order_weight * ((t + 1) / T if cfg.second_order_anneal else 1.0)
        if cfg.second_order_center:
            Rm = np.where(valid, R, 0.0)
            cnt = valid.sum(axis=1, keepdims=True)
            row_mean = np.divide(Rm.sum(axis=1, keepdims=True), np.maximum(cnt, 1))
            R = np.where(valid, R - row_mean, 0.0)
        S_eff = np.asarray(S, dtype=np.float64) + lam * R
        P, pa, pb = match_probability(S_eff, valid, cfg)
    components['second_order'] = R
    return (S_eff, P, pa, pb)

def match_nodes(nodes_a: Sequence[Node], nodes_b: Sequence[Node], image_shape: Optional[Tuple[int, int]], cfg: MatchConfig) -> MatchResult:
    n, m = (len(nodes_a), len(nodes_b))
    if n == 0 or m == 0:
        return MatchResult(S=np.zeros((n, m)), P=np.zeros((n, m)), pairs=[], matched_a=np.zeros(n, dtype=bool), matched_b=np.zeros(m, dtype=bool), unmatched_prob_a=np.ones(n), unmatched_prob_b=np.ones(m))
    shape = infer_image_shape(nodes_a, nodes_b, image_shape)
    S, components = compute_similarity(nodes_a, nodes_b, shape, cfg)
    valid = valid_pairs(nodes_a, nodes_b, cfg)
    components['valid'] = valid
    if cfg.second_order_weight > 0 and cfg.matching == 'sinkhorn':
        S, P, pa, pb = _progressive_second_order(nodes_a, nodes_b, S, valid, cfg, components)
    else:
        P, pa, pb = match_probability(S, valid, cfg)
    return result_from_probability(S, P, valid, cfg, components, pa, pb)

def union_masks(nodes_a: Sequence[Node], nodes_b: Sequence[Node], select_a: np.ndarray, select_b: np.ndarray, image_shape: Tuple[int, int]) -> np.ndarray:
    h, w = (int(image_shape[0]), int(image_shape[1]))
    change = np.zeros((h, w), dtype=bool)
    for nodes, select in ((nodes_a, select_a), (nodes_b, select_b)):
        select = np.asarray(select, dtype=bool)
        for k, node in enumerate(nodes):
            if select[k] and node.mask is not None and (node.mask.shape[:2] == (h, w)):
                change |= node.mask.astype(bool)
    return change.astype(np.uint8)

def change_map_from_matches(nodes_a: Sequence[Node], nodes_b: Sequence[Node], matched_a: np.ndarray, matched_b: np.ndarray, image_shape: Tuple[int, int]) -> np.ndarray:
    return union_masks(nodes_a, nodes_b, ~np.asarray(matched_a, dtype=bool), ~np.asarray(matched_b, dtype=bool), image_shape)

def change_map_from_result(nodes_a: Sequence[Node], nodes_b: Sequence[Node], result: MatchResult, image_shape: Tuple[int, int]) -> np.ndarray:
    return union_masks(nodes_a, nodes_b, result.changed_a, result.changed_b, image_shape)

def _concat_state(parts, attr: str, size: int) -> np.ndarray:
    out = np.empty(size, dtype=object)
    offset = 0
    for _, _, r in parts:
        st = getattr(r, attr)
        out[offset:offset + len(st)] = st
        offset += len(st)
    return out

def concat_results(parts: Sequence[Tuple[Sequence[Node], Sequence[Node], MatchResult]]) -> Tuple[List[Node], List[Node], MatchResult]:
    nodes_a: List[Node] = []
    nodes_b: List[Node] = []
    for na, nb, _ in parts:
        nodes_a.extend(na)
        nodes_b.extend(nb)
    n, m = (len(nodes_a), len(nodes_b))
    S = np.zeros((n, m))
    P = np.zeros((n, m))
    matched_a = np.zeros(n, dtype=bool)
    matched_b = np.zeros(m, dtype=bool)
    pa_all = np.ones(n)
    pb_all = np.ones(m)
    comp_keys = set()
    for _, _, r in parts:
        comp_keys.update(r.components.keys())
    components = {k: np.zeros((n, m), dtype=bool if k in ('overlap_activated', 'valid') else np.float64) for k in comp_keys}
    pairs: List[Tuple[int, int]] = []
    recovered: List[Tuple[int, int]] = []
    stats: Dict[str, int] = {}
    oa = ob = 0
    for na, nb, r in parts:
        ka, kb = (len(na), len(nb))
        S[oa:oa + ka, ob:ob + kb] = r.S
        P[oa:oa + ka, ob:ob + kb] = r.P
        matched_a[oa:oa + ka] = r.matched_a
        matched_b[ob:ob + kb] = r.matched_b
        if r.unmatched_prob_a is not None:
            pa_all[oa:oa + ka] = r.unmatched_prob_a
        if r.unmatched_prob_b is not None:
            pb_all[ob:ob + kb] = r.unmatched_prob_b
        for k, v in r.components.items():
            if v.shape == (ka, kb):
                components[k][oa:oa + ka, ob:ob + kb] = v
        pairs.extend(((i + oa, j + ob) for i, j in r.pairs))
        recovered.extend(((i + oa, j + ob) for i, j in r.recovered))
        for k, v in r.stats.items():
            stats[k] = stats.get(k, 0) + int(v)
        oa += ka
        ob += kb
    return (nodes_a, nodes_b, MatchResult(S, P, pairs, matched_a, matched_b, components, pa_all, pb_all, _concat_state(parts, 'state_a', n), _concat_state(parts, 'state_b', m), recovered, stats))
