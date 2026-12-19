"""Inference pipeline module — PLACEHOLDER.

The full implementation of this module (SAM 3 wrapper, sliding-window and
multi-prompt candidate extraction, node building, node cache and the end-to-end
pipeline) is withheld for anonymous review and will be released once the paper is
accepted.

This placeholder only keeps the public API signatures.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

FLOWS = ("aggregated", "per_class")


class Sam3Segmenter:
    """SAM 3 segmentation wrapper (placeholder)."""

    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "Sam3Segmenter: implementation withheld for anonymous review; "
            "it will be released after the paper is accepted."
        )


class NodeCache:
    """Candidate-node disk cache (placeholder)."""

    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "NodeCache: implementation withheld for anonymous review; "
            "it will be released after the paper is accepted."
        )


class GraphCDPipeline:
    """End-to-end pipeline: SAM 3 candidates -> candidate optimization ->
    cross-temporal matching -> graph consistency check -> change map (placeholder)."""

    def __init__(
        self,
        sam3_checkpoint: str,
        prompts: Sequence[str],
        match_cfg=None,
        candidate_cfg=None,
        graph_cfg=None,
        device: str = "cuda",
        resolution: int = 1008,
        confidence_threshold: float = 0.5,
        feature_key: Optional[str] = "backbone_fpn",
        flow: str = "aggregated",
        cache_dir: Optional[str] = None,
        window_size: int = 0,
        window_stride: int = 0,
        merge_iou: float = 0.5,
        merge_containment: float = 0.8,
        merge_prompts: bool = True,
    ):
        raise NotImplementedError(
            "GraphCDPipeline: implementation withheld for anonymous review; "
            "it will be released after the paper is accepted."
        )


def relax_similarity_floor(match_cfg):
    """Similarity floor used when relaxing the matching threshold."""
    return (match_cfg.dustbin_score
            if match_cfg.matching in ("sinkhorn", "hungarian_dustbin")
            else match_cfg.match_threshold)


def build_match_groups(*args, **kwargs):
    raise NotImplementedError(
        "build_match_groups: implementation withheld for anonymous review; "
        "it will be released after the paper is accepted."
    )


def semantic_maps(*args, **kwargs):
    raise NotImplementedError(
        "semantic_maps: implementation withheld for anonymous review; "
        "it will be released after the paper is accepted."
    )
