from __future__ import annotations
from typing import List, Optional, Sequence, Tuple
import numpy as np
from models import Node
_EPS = 1e-09

def neighbour_lists(nodes: Sequence[Node], adjacency_factor: float=6.0, max_neighbors: int=8) -> List[List[int]]:
    n = len(nodes)
    if n < 2:
        return [[] for _ in range(n)]
    c = np.array([x.centroid for x in nodes], dtype=np.float64)
    r = np.sqrt(np.maximum([float(x.area) for x in nodes], 1.0) / np.pi)
    d = np.sqrt(((c[:, None, :] - c[None, :, :]) ** 2).sum(axis=2))
    allowed = (d <= adjacency_factor * (r[:, None] + r[None, :])) & ~np.eye(n, dtype=bool)
    adj: List[set] = [set() for _ in range(n)]
    for i in range(n):
        cand = np.flatnonzero(allowed[i])
        for j in cand[np.argsort(d[i, cand])][:max_neighbors]:
            adj[i].add(int(j))
            adj[int(j)].add(i)
    return [sorted(s) for s in adj]

def _spacing(centroids: np.ndarray, adj: Sequence[Sequence[int]]) -> np.ndarray:
    n = len(centroids)
    out = np.ones(n, dtype=np.float64)
    for i in range(n):
        if adj[i]:
            d = np.linalg.norm(centroids[list(adj[i])] - centroids[i], axis=1)
            out[i] = float(d.mean()) if d.size else 1.0
    return np.maximum(out, 1.0)

def _side_consistency(c_self: np.ndarray, c_other: np.ndarray, area_self: np.ndarray, area_other: np.ndarray, adj_self: Sequence[Sequence[int]], spacing_self: np.ndarray, W: np.ndarray, scale: float) -> np.ndarray:
    n_self, n_other = W.shape
    R = np.zeros((n_self, n_other), dtype=np.float64)
    if n_self == 0 or n_other == 0:
        return R
    V = c_other[None, :, :] - c_self[:, None, :]
    row = W.sum(axis=1)
    Wn = W / np.maximum(row, _EPS)[:, None]
    mean_shift = Wn @ c_other - c_self
    radius = np.sqrt(np.maximum(np.maximum(area_self[:, None], area_other[None, :]), 1.0) / np.pi)
    sigma = float(scale) * np.maximum(np.maximum(0.5 * spacing_self[:, None], 0.75 * radius), 1.0)
    for i in range(n_self):
        ks = [k for k in adj_self[i] if row[k] > _EPS]
        if not ks:
            continue
        acc = np.zeros(n_other, dtype=np.float64)
        for k in ks:
            d = np.linalg.norm(V[i] - mean_shift[k], axis=1)
            acc += np.exp(-d / sigma[i])
        R[i] = acc / len(ks)
    return R

def relative_shift_consistency(nodes_a: Sequence[Node], nodes_b: Sequence[Node], P: np.ndarray, adj_a: Optional[Sequence[Sequence[int]]]=None, adj_b: Optional[Sequence[Sequence[int]]]=None, scale: float=1.0, symmetric: bool=True, adjacency_factor: float=6.0, max_neighbors: int=8) -> np.ndarray:
    n, m = P.shape
    if n == 0 or m == 0:
        return np.zeros((n, m), dtype=np.float64)
    cA = np.array([x.centroid for x in nodes_a], dtype=np.float64)
    cB = np.array([x.centroid for x in nodes_b], dtype=np.float64)
    aA = np.array([float(x.area) for x in nodes_a], dtype=np.float64)
    aB = np.array([float(x.area) for x in nodes_b], dtype=np.float64)
    if adj_a is None:
        adj_a = neighbour_lists(nodes_a, adjacency_factor, max_neighbors)
    if adj_b is None:
        adj_b = neighbour_lists(nodes_b, adjacency_factor, max_neighbors)
    R_a = _side_consistency(cA, cB, aA, aB, adj_a, _spacing(cA, adj_a), P, scale)
    if not symmetric:
        return R_a
    R_b = _side_consistency(cB, cA, aB, aA, adj_b, _spacing(cB, adj_b), P.T, scale)
    return 0.5 * (R_a + R_b.T)
