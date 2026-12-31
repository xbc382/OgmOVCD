from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np

def load_sam3_processor(checkpoint_path: str, device: str='cuda', resolution: int=1008, confidence_threshold: float=0.5):
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model
    model = build_sam3_image_model(checkpoint_path=checkpoint_path, device=device, eval_mode=True)
    processor = Sam3Processor(model, resolution=resolution, device=device, confidence_threshold=confidence_threshold)
    return (model, processor)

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
