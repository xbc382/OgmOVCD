"""Candidate mask optimization module — PLACEHOLDER.

The full implementation of this module (same-time-phase deduplication / NMS and
DBSCAN-based outlier candidate removal) is withheld for anonymous review and will
be released once the paper is accepted.

This placeholder only keeps the public configuration class and API signatures.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Dict, List, Sequence

from models import Node


@dataclass
class CandidateConfig:
    """Hyper-parameters of candidate mask optimization (defaults)."""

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
            raise ValueError("dbscan_eps must be > 0")
        if self.dbscan_min_samples < 2:
            raise ValueError("dbscan_min_samples must be >= 2")
        for name in ("containment_thresh", "nms_iou_thresh"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class CandidateOutput:
    """Container for the optimized candidate nodes of one pair."""

    nodes_a: List[Node]
    nodes_b: List[Node]
    rejected_a: List[Node] = None
    rejected_b: List[Node] = None
    stats: Dict[str, int] = None


def with_modules(cfg: CandidateConfig, dedup: bool = False, dbscan: bool = False) -> CandidateConfig:
    """Return a copy of cfg with only the given modules enabled (for ablations)."""
    return replace(cfg, dedup=dedup, dbscan=dbscan)


def optimize_candidates(*args, **kwargs):
    raise NotImplementedError(
        "optimize_candidates: implementation withheld for anonymous review; "
        "it will be released after the paper is accepted."
    )
