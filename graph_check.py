"""Graph-structure consistency check module — PLACEHOLDER.

The full implementation of this module (object graph construction and the
relax / cover / noise consistency steps) is withheld for anonymous review and will
be released once the paper is accepted.

This placeholder only keeps the public configuration class and API signatures.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Sequence

from models import Node

GRAPH_STEPS = ("relax", "cover", "noise")


@dataclass
class GraphCheckConfig:
    """Hyper-parameters of the graph-structure consistency check (defaults)."""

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
            raise ValueError("relaxed_ratio must be in (0, 1]")
        if not 0.0 < self.relaxed_min <= 1.0:
            raise ValueError("relaxed_min must be in (0, 1]")
        if self.adjacency_factor <= 0 or self.max_neighbors < 1 or self.min_neighbors < 1:
            raise ValueError("adjacency_factor / max_neighbors / min_neighbors must be positive")

    @property
    def enabled_steps(self) -> List[str]:
        return [s for s in GRAPH_STEPS if getattr(self, s)]

    def to_dict(self) -> Dict:
        return asdict(self)


def with_steps(cfg: GraphCheckConfig, steps: Sequence[str]) -> GraphCheckConfig:
    """Return a copy of cfg with only the given steps enabled (for ablations)."""
    unknown = [s for s in steps if s not in GRAPH_STEPS]
    if unknown:
        raise ValueError(f"unknown graph check step(s): {unknown}")
    return GraphCheckConfig(**{**cfg.to_dict(), **{s: (s in steps) for s in GRAPH_STEPS}})


def build_adjacency(*args, **kwargs):
    raise NotImplementedError(
        "build_adjacency: implementation withheld for anonymous review; "
        "it will be released after the paper is accepted."
    )


def graph_structure_check(*args, **kwargs):
    raise NotImplementedError(
        "graph_structure_check: implementation withheld for anonymous review; "
        "it will be released after the paper is accepted."
    )
