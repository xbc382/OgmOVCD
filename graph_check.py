from __future__ import annotations
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from core import MatchResult
from models import Node
GRAPH_STEPS = ('relax', 'cover', 'noise')

@dataclass
class GraphCheckConfig:
    relax: bool = True
    cover: bool = True
    noise: bool = True
    adjacency_factor: float = 6.0
    max_neighbors: int = 8
    min_neighbors: int = 2
    shift_tolerance: float = 0.3
    shift_spread_floor: float = 2.0
    relaxed_ratio: float = 0.5
    relaxed_min: float = 0.35
    relaxed_mutual_best: bool = True
    cover_ratio: float = 0.7
    noise_area_ratio: float = 0.0002
    noise_small_relative: float = 0.1
    noise_score_thresh: float = 0.7

    def __post_init__(self) -> None:
        if not 0.0 < self.relaxed_ratio <= 1.0:
            raise ValueError('relaxed_ratio 必须在 (0,1] 内')
        if not 0.0 < self.relaxed_min <= 1.0:
            raise ValueError('relaxed_min 必须在 (0,1] 内')
        if self.adjacency_factor <= 0 or self.max_neighbors < 1 or self.min_neighbors < 1:
            raise ValueError('adjacency_factor / max_neighbors / min_neighbors 必须为正')
        for name in ('shift_tolerance', 'cover_ratio', 'noise_score_thresh', 'noise_small_relative'):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f'{name} 必须在 [0,1] 内')
        if self.shift_spread_floor < 0.0:
            raise ValueError('shift_spread_floor 必须为非负数')

    @property
    def enabled_steps(self) -> List[str]:
        return [s for s in GRAPH_STEPS if getattr(self, s)]

    def to_dict(self) -> Dict:
        return asdict(self)

def build_adjacency(nodes: Sequence[Node], cfg: GraphCheckConfig) -> List[List[int]]:
    n = len(nodes)
    if n < 2:
        return [[] for _ in range(n)]
    c = np.array([x.centroid for x in nodes], dtype=np.float64)
    r = np.sqrt(np.maximum([float(x.area) for x in nodes], 1.0) / np.pi)
    d = np.sqrt(((c[:, None, :] - c[None, :, :]) ** 2).sum(axis=2))
    allowed = (d <= cfg.adjacency_factor * (r[:, None] + r[None, :])) & ~np.eye(n, dtype=bool)
    adj: List[set] = [set() for _ in range(n)]
    for i in range(n):
        cand = np.flatnonzero(allowed[i])
        for j in cand[np.argsort(d[i, cand])][:cfg.max_neighbors]:
            adj[i].add(int(j))
            adj[int(j)].add(i)
    return [sorted(s) for s in adj]

def neighbourhood_states(nodes: Sequence[Node], nodes_other: Sequence[Node], adj: Sequence[Sequence[int]], partner: np.ndarray, cfg: GraphCheckConfig) -> Tuple[np.ndarray, Dict[int, Dict]]:
    states = np.empty(len(nodes), dtype=object)
    info: Dict[int, Dict] = {}
    for i, node in enumerate(nodes):
        nbrs = adj[i]
        spacing = []
        shifts = []
        for k in nbrs:
            spacing.append(float(np.hypot(*np.subtract(nodes[k].centroid, node.centroid))))
            p = int(partner[k])
            if p >= 0:
                shifts.append(np.subtract(nodes_other[p].centroid, nodes[k].centroid))
        sp = float(np.mean(spacing)) if spacing else 1.0
        n_matched = len(shifts)
        if n_matched >= cfg.min_neighbors:
            V = np.array(shifts, dtype=np.float64)
            mean_v = V.mean(axis=0)
            spread = float(np.linalg.norm(V - mean_v, axis=1).mean())
            mag = float(np.median(np.linalg.norm(V, axis=1)))
            rel = spread / max(mag, 0.001)
            stable = spread <= 1e-06 or rel <= cfg.shift_tolerance or spread <= cfg.shift_spread_floor
            states[i] = 'stable' if stable else 'chaotic'
        else:
            mean_v, spread, rel = (None, 0.0, 1.0)
            states[i] = 'insufficient'
        info[i] = {'mean_shift': mean_v, 'spread': spread, 'rel': rel, 'spacing': sp, 'n_matched': n_matched, 'n_neighbors': len(nbrs)}
    return (states, info)

def _bbox(mask: np.ndarray) -> Tuple[int, int, int, int]:
    rows = np.flatnonzero(mask.any(axis=1))
    if rows.size == 0:
        return (0, 0, 0, 0)
    cols = np.flatnonzero(mask.any(axis=0))
    return (int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1)

def covered_fraction(node: Node, cands: Sequence[Node]) -> float:
    if node.area <= 0 or not cands:
        return 0.0
    y0, y1, x0, x1 = _bbox(node.mask)
    if y1 <= y0 or x1 <= x0:
        return 0.0
    target = node.mask[y0:y1, x0:x1]
    total = int(np.count_nonzero(target))
    if total == 0:
        return 0.0
    covered = np.zeros(target.shape, dtype=bool)
    for c in cands:
        cy0, cy1, cx0, cx1 = _bbox(c.mask)
        iy0, iy1 = (max(y0, cy0), min(y1, cy1))
        ix0, ix1 = (max(x0, cx0), min(x1, cx1))
        if iy1 <= iy0 or ix1 <= ix0:
            continue
        covered[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0] |= c.mask[iy0:iy1, ix0:ix1]
        if int(np.count_nonzero(covered & target)) == total:
            return 1.0
    return float(np.count_nonzero(covered & target)) / total

def _displacement_ok(i: int, j: int, nodes_a: Sequence[Node], nodes_b: Sequence[Node], states: Dict[str, np.ndarray], infos: Dict[str, Dict[int, Dict]], cfg: GraphCheckConfig) -> bool:
    options = []
    if states['a'][i] == 'stable':
        options.append((infos['a'][i]['n_matched'], 0))
    if states['b'][j] == 'stable':
        options.append((infos['b'][j]['n_matched'], 1))
    if not options:
        return False
    side = max(options)[1]
    if side == 0:
        st = infos['a'][i]
        actual = np.subtract(nodes_b[j].centroid, nodes_a[i].centroid)
    else:
        st = infos['b'][j]
        actual = np.subtract(nodes_a[i].centroid, nodes_b[j].centroid)
    if st['mean_shift'] is None:
        return False
    radius = float(np.sqrt(max(nodes_a[i].area, nodes_b[j].area) / np.pi))
    tol = max(0.5 * st['spacing'], 0.75 * radius, 1.0)
    return float(np.linalg.norm(actual - st['mean_shift'])) <= tol

def graph_structure_check(nodes_a: Sequence[Node], nodes_b: Sequence[Node], result: MatchResult, image_shape: Tuple[int, int], cfg: GraphCheckConfig, match_threshold: float=0.5, similarity_floor: float=0.5, adj_a: Optional[List[List[int]]]=None, adj_b: Optional[List[List[int]]]=None) -> Tuple[MatchResult, Dict]:
    n, m = (len(nodes_a), len(nodes_b))
    h, w = (int(image_shape[0]), int(image_shape[1]))
    if adj_a is None:
        adj_a = build_adjacency(nodes_a, cfg)
    if adj_b is None:
        adj_b = build_adjacency(nodes_b, cfg)
    state_a = result.state_a.copy() if result.state_a is not None else np.array(['matched' if x else 'changed' for x in result.matched_a], dtype=object)
    state_b = result.state_b.copy() if result.state_b is not None else np.array(['matched' if x else 'changed' for x in result.matched_b], dtype=object)
    pairs = list(result.pairs)
    partner_a = np.full(n, -1, dtype=np.int64)
    partner_b = np.full(m, -1, dtype=np.int64)
    for i, j in pairs:
        partner_a[i] = j
        partner_b[j] = i
    states_nb_a, info_a = neighbourhood_states(nodes_a, nodes_b, adj_a, partner_a, cfg)
    states_nb_b, info_b = neighbourhood_states(nodes_b, nodes_a, adj_b, partner_b, cfg)
    states = {'a': states_nb_a, 'b': states_nb_b}
    infos = {'a': info_a, 'b': info_b}
    stats = {'graph_stable': int((states_nb_a == 'stable').sum() + (states_nb_b == 'stable').sum()), 'graph_insufficient': int((states_nb_a == 'insufficient').sum() + (states_nb_b == 'insufficient').sum()), 'graph_chaotic': int((states_nb_a == 'chaotic').sum() + (states_nb_b == 'chaotic').sum()), 'relax_recovered': 0, 'covered': 0, 'noise_suppressed': 0}
    valid = result.components.get('valid')
    if valid is None or valid.shape != (n, m):
        valid = np.ones((n, m), dtype=bool)
    theta = max(float(match_threshold) * cfg.relaxed_ratio, cfg.relaxed_min)
    if cfg.relax and n and m:
        idx_a = np.flatnonzero(state_a != 'matched')
        idx_b = np.flatnonzero(state_b != 'matched')
        if idx_a.size and idx_b.size:
            P_sub = result.P[np.ix_(idx_a, idx_b)]
            S_sub = result.S[np.ix_(idx_a, idx_b)]
            base_valid = valid[np.ix_(idx_a, idx_b)]
            stable_end = (states_nb_a[idx_a] == 'stable')[:, None] | (states_nb_b[idx_b] == 'stable')[None, :]
            pass_p = base_valid & (P_sub >= theta)
            pass_s = base_valid & (S_sub >= similarity_floor)

            def _mutual(gate: np.ndarray, score: np.ndarray) -> np.ndarray:
                if not cfg.relaxed_mutual_best:
                    return gate
                sc = np.where(gate, score, -np.inf)
                best_r, best_c = (sc.argmax(axis=1), sc.argmax(axis=0))
                m = np.zeros_like(gate)
                for r, c in enumerate(best_r):
                    if np.isfinite(sc[r, c]) and best_c[c] == r:
                        m[r, c] = True
                return gate & m
            ok = (_mutual(pass_p, P_sub) | _mutual(pass_s, S_sub)) & stable_end
            cand_score = np.where(pass_p, P_sub, np.where(pass_s, S_sub, -np.inf))
            rows, cols = np.nonzero(ok)
            order = np.argsort(-cand_score[rows, cols], kind='stable')
            for r, c in zip(rows[order], cols[order]):
                i, j = (int(idx_a[r]), int(idx_b[c]))
                if state_a[i] != 'changed' or state_b[j] != 'changed':
                    continue
                if not _displacement_ok(i, j, nodes_a, nodes_b, states, infos, cfg):
                    continue
                state_a[i] = state_b[j] = 'recovered'
                stats['relax_recovered'] += 1
    if cfg.cover:
        for side in ('a', 'b'):
            nodes_self, nodes_other = (nodes_a, nodes_b) if side == 'a' else (nodes_b, nodes_a)
            state_self, state_other = (state_a, state_b) if side == 'a' else (state_b, state_a)
            nb_self = states_nb_a if side == 'a' else states_nb_b
            sources: Dict[str, List[Node]] = {}
            for k, node in enumerate(nodes_other):
                if state_other[k] == 'matched':
                    sources.setdefault(node.label, []).append(node)
            for i, node in enumerate(nodes_self):
                if state_self[i] != 'changed' or nb_self[i] == 'chaotic':
                    continue
                cands = sources.get(node.label, [])
                if not cands:
                    continue
                if covered_fraction(node, cands) >= cfg.cover_ratio:
                    state_self[i] = 'covered'
                    stats['covered'] += 1
    if cfg.noise:
        min_area_abs = cfg.noise_area_ratio * h * w
        labels = [n.label for n in list(nodes_a) + list(nodes_b)]
        med_area = {}
        for lab in labels:
            areas = [n.area for n in list(nodes_a) + list(nodes_b) if n.label == lab]
            med_area[lab] = float(np.median(areas)) if areas else 0.0
        for side in ('a', 'b'):
            nodes_self = nodes_a if side == 'a' else nodes_b
            state_self = state_a if side == 'a' else state_b
            adj_self = adj_a if side == 'a' else adj_b
            for i, node in enumerate(nodes_self):
                if state_self[i] != 'changed':
                    continue
                small_abs = node.area < min_area_abs
                small_rel = node.area < cfg.noise_small_relative * med_area.get(node.label, 0.0)
                if len(adj_self[i]) == 0 and (small_abs or small_rel) and (node.score < cfg.noise_score_thresh):
                    state_self[i] = 'noise'
                    stats['noise_suppressed'] += 1
    matched_a = state_a == 'matched'
    matched_b = state_b == 'matched'
    new = MatchResult(S=result.S, P=result.P, pairs=pairs, matched_a=matched_a, matched_b=matched_b, components=result.components, unmatched_prob_a=result.unmatched_prob_a, unmatched_prob_b=result.unmatched_prob_b, state_a=state_a, state_b=state_b, recovered=[], stats={**result.stats, **stats})
    info = {'stats': stats, 'neighbourhood_a': info_a, 'neighbourhood_b': info_b, 'apply_filter': False}
    return (new, info)

def with_steps(cfg: GraphCheckConfig, steps: Sequence[str]) -> GraphCheckConfig:
    unknown = [s for s in steps if s not in GRAPH_STEPS]
    if unknown:
        raise ValueError(f'未知的图结构一致性校验步骤: {unknown}')
    return GraphCheckConfig(**{**cfg.to_dict(), **{s: s in steps for s in GRAPH_STEPS}})
