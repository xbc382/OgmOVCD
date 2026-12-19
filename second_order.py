"""Second-order (neighbourhood relative-displacement consistency) term — PLACEHOLDER.

The full implementation of this module is withheld for anonymous review and will
be released once the paper is accepted.

This placeholder only keeps the public API signatures.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np

from models import Node

def neighbour_lists(*args, **kwargs) -> List[List[int]]:
    raise NotImplementedError(
        "neighbour_lists: implementation withheld for anonymous review; "
        "it will be released after the paper is accepted."
    )

def relative_shift_consistency(*args, **kwargs) -> np.ndarray:
    raise NotImplementedError(
        "relative_shift_consistency: implementation withheld for anonymous review; "
        "it will be released after the paper is accepted."
    )
