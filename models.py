from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

@dataclass
class Node:

    node_id: int
    time: str
    label: str
    mask: np.ndarray
    score: float
    centroid: Tuple[float, float]
    area: int
    feat: Optional[np.ndarray] = None
