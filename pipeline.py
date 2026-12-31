from __future__ import annotations
import gzip
import json
import os
import pickle
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from candidate_opt import CandidateConfig, CandidateOutput, optimize_candidates
from core import MatchConfig, MatchResult, change_map_from_result, concat_results, match_nodes
from graph_check import GraphCheckConfig, build_adjacency, graph_structure_check
from models import Node, load_sam3_processor
_SAM3_OUTER_DIR = Path(__file__).resolve().parent / 'sam3'
if str(_SAM3_OUTER_DIR) not in sys.path:
    sys.path.insert(0, str(_SAM3_OUTER_DIR))
FLOWS = ('aggregated', 'per_class')
FILTER_MODES = ('overlap', 'none')

def ensure_rgb(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        image = np.stack([image] * 3, axis=-1)
    elif image.ndim == 3 and image.shape[2] == 4:
        image = image[:, :, :3]
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    return image

class Sam3Segmenter:

    def __init__(self, checkpoint_path: str, device: str='cuda', resolution: int=1008, confidence_threshold: float=0.5, window_size: int=0, window_stride: int=0, merge_iou: float=0.5, merge_containment: float=0.8, merge_prompts: bool=True):
        self.window_size = int(window_size)
        self.window_stride = int(window_stride)
        self.merge_iou = float(merge_iou)
        self.merge_containment = float(merge_containment)
        self.merge_prompts = bool(merge_prompts)
        self.model, self.processor = load_sam3_processor(checkpoint_path=checkpoint_path, device=device, resolution=resolution, confidence_threshold=confidence_threshold)

    def segment_with_prompts(self, image: np.ndarray, prompts: Sequence[str]) -> Tuple[Dict, List[Dict]]:
        import torch
        from PIL import Image
        with torch.inference_mode():
            pil = image if isinstance(image, Image.Image) else Image.fromarray(ensure_rgb(image))
            state = self.processor.set_image(pil)
            results = []
            for prompt in prompts:
                prompt_state = self.processor.set_text_prompt(prompt=prompt, state=state)
                results.append({'prompt': prompt, 'masks': prompt_state.get('masks'), 'scores': prompt_state.get('scores'), 'boxes': prompt_state.get('boxes'), 'backbone_out': prompt_state.get('backbone_out')})
        return (state, results)

    def segment_windowed_nodes(self, image: np.ndarray, prompts: Sequence[str], time: str, feature_key: Optional[str]='backbone_fpn', base_label: Optional[str]=None) -> List['Node']:
        H, W = image.shape[:2]
        win = int(self.window_size)
        stride = int(self.window_stride) if self.window_stride else max(1, win // 2)
        insts: List[Dict] = []
        for y0 in _window_starts(H, win, stride):
            for x0 in _window_starts(W, win, stride):
                y1, x1 = (min(y0 + win, H), min(x0 + win, W))
                crop = image[y0:y1, x0:x1]
                _, results = self.segment_with_prompts(crop, prompts)
                for res in results:
                    for node in build_nodes(res['masks'], res['scores'], res['prompt'], res['backbone_out'], time, feature_key):
                        full = np.zeros((H, W), dtype=bool)
                        full[y0:y1, x0:x1] = node.mask
                        ys, xs = np.nonzero(full)
                        insts.append({'mask': full, 'score': float(node.score), 'label': node.label, 'feat': node.feat, 'area': int(node.area), 'bbox': (int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1)})
        merged = merge_instances(insts, self.merge_iou, self.merge_containment, merge_labels=self.merge_prompts)
        nodes: List['Node'] = []
        for i, m in enumerate(merged):
            ys, xs = np.nonzero(m['mask'])
            label = base_label if self.merge_prompts and base_label else m['label']
            nodes.append(Node(node_id=i, time=time, label=label, mask=m['mask'], score=float(m['score']), centroid=(float(xs.mean()), float(ys.mean())), area=int(m['area']), feat=m['feat']))
        return nodes

def _extract_feature_map(backbone_out: Optional[Dict], feature_key: Optional[str]=None):
    if backbone_out is None:
        return None
    fmap = None
    if feature_key and feature_key in backbone_out:
        fmap = backbone_out[feature_key]
    else:
        for key in ('backbone_fpn', 'vision_features'):
            if key in backbone_out:
                fmap = backbone_out[key]
                break
    if isinstance(fmap, (list, tuple)):
        fmap = fmap[0] if fmap else None
    return fmap

def _mask_pooling(feature_map, mask: np.ndarray, centroid: Tuple[float, float]) -> Optional[np.ndarray]:
    import torch
    import torch.nn.functional as F
    if feature_map is None or not isinstance(feature_map, torch.Tensor):
        return None
    with torch.inference_mode():
        feat = feature_map[0] if feature_map.ndim == 4 else feature_map
        if feat.ndim != 3:
            return None
        feat = feat.float()
        c, fh, fw = feat.shape
        m = torch.from_numpy(mask.astype(np.float32)).to(feat.device)[None, None]
        weight = F.interpolate(m, size=(fh, fw), mode='area')[0, 0]
        total = weight.sum()
        if total.item() <= 0:
            h, w = mask.shape[:2]
            x = min(int(centroid[0] / max(w, 1) * fw), fw - 1)
            y = min(int(centroid[1] / max(h, 1) * fh), fh - 1)
            return feat[:, y, x].cpu().numpy()
        pooled = (feat * weight[None]).sum(dim=(1, 2)) / total
        return pooled.cpu().numpy()

def _window_starts(size: int, window: int, stride: int) -> List[int]:
    if window <= 0 or size <= window:
        return [0]
    starts = list(range(0, size - window + 1, stride))
    if starts[-1] != size - window:
        starts.append(size - window)
    return starts

def merge_instances(instances: Sequence[Dict], iou_thresh: float=0.5, containment_thresh: float=0.8, merge_labels: bool=True) -> List[Dict]:
    order = sorted(range(len(instances)), key=lambda i: -float(instances[i]['score']))
    kept: List[Dict] = []
    for idx in order:
        inst = instances[idx]
        y0, y1, x0, x1 = inst['bbox']
        area = int(inst['area'])
        merged = False
        for k in kept:
            if not merge_labels and k['label'] != inst['label']:
                continue
            ky0, ky1, kx0, kx1 = k['bbox']
            iy0, iy1 = (max(y0, ky0), min(y1, ky1))
            ix0, ix1 = (max(x0, kx0), min(x1, kx1))
            if iy0 >= iy1 or ix0 >= ix1:
                continue
            inter = int(np.count_nonzero(inst['mask'][iy0:iy1, ix0:ix1] & k['mask'][iy0:iy1, ix0:ix1]))
            if inter == 0:
                continue
            iou = inter / (area + k['area'] - inter)
            contain = inter / max(1, min(area, k['area']))
            if iou < iou_thresh and contain < containment_thresh:
                continue
            k['mask'] = k['mask'] | inst['mask']
            k['area'] = int(np.count_nonzero(k['mask']))
            ys, xs = np.nonzero(k['mask'])
            k['bbox'] = (int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1)
            merged = True
            break
        if not merged:
            kept.append({'mask': inst['mask'].copy(), 'score': float(inst['score']), 'label': inst['label'], 'feat': inst['feat'], 'area': area, 'bbox': (y0, y1, x0, x1)})
    return kept

def build_nodes(masks, scores, label: str, backbone_out: Optional[Dict], time: str, feature_key: Optional[str]='backbone_fpn') -> List[Node]:
    nodes: List[Node] = []
    if masks is None or scores is None:
        return nodes
    feature_map = _extract_feature_map(backbone_out, feature_key)
    mask_np = masks.detach().cpu().numpy()
    score_np = scores.detach().float().cpu().numpy().reshape(-1)
    for idx in range(mask_np.shape[0]):
        mask = mask_np[idx, 0] if mask_np[idx].ndim == 3 else mask_np[idx]
        mask = mask > 0.5 if mask.dtype != np.bool_ else mask
        ys, xs = np.nonzero(mask)
        if xs.size == 0:
            continue
        centroid = (float(xs.mean()), float(ys.mean()))
        nodes.append(Node(node_id=idx, time=time, label=label, mask=mask, score=float(score_np[idx]), centroid=centroid, area=int(xs.size), feat=_mask_pooling(feature_map, mask, centroid)))
    return nodes

@dataclass
class PairOutput:
    nodes_a: List[Node]
    nodes_b: List[Node]
    result: MatchResult
    change_map: np.ndarray
    rejected_a: List[Node]
    rejected_b: List[Node]
    stats: Dict[str, int]
    timing: Dict[str, Optional[float]] = field(default_factory=dict)

def _ordered_labels(prompts: Sequence[str], nodes: Sequence[Node]) -> List[str]:
    labels = list(dict.fromkeys(prompts))
    for n in nodes:
        if n.label not in labels:
            labels.append(n.label)
    return labels

def group_nodes(nodes_a_raw: Sequence[Node], nodes_b_raw: Sequence[Node], prompts: Sequence[str], flow: str='aggregated') -> List[Tuple[Optional[str], List[Node], List[Node]]]:
    if flow == 'aggregated':
        return [(None, list(nodes_a_raw), list(nodes_b_raw))]
    if flow == 'per_class':
        return [(label, [n for n in nodes_a_raw if n.label == label], [n for n in nodes_b_raw if n.label == label]) for label in _ordered_labels(prompts, list(nodes_a_raw) + list(nodes_b_raw))]
    raise ValueError(f'flow 必须是 {FLOWS} 之一，收到 {flow!r}')

def build_match_groups(nodes_a_raw: Sequence[Node], nodes_b_raw: Sequence[Node], prompts: Sequence[str], candidate_cfg: CandidateConfig, image_shape: Tuple[int, int], flow: str='aggregated') -> Tuple[List[Tuple[Optional[str], List[Node], List[Node]]], CandidateOutput]:
    groups = group_nodes(nodes_a_raw, nodes_b_raw, prompts, flow)
    out_groups, rej_a, rej_b, stats = ([], [], [], {})
    for label, na, nb in groups:
        opt = optimize_candidates(na, nb, image_shape, candidate_cfg)
        out_groups.append((label, opt.nodes_a, opt.nodes_b))
        rej_a.extend(opt.rejected_a)
        rej_b.extend(opt.rejected_b)
        for k, v in opt.stats.items():
            stats[k] = stats.get(k, 0) + v
    return (out_groups, CandidateOutput([], [], rej_a, rej_b, stats))

def _ordering_fingerprint(nodes: Sequence[Node]) -> Tuple:
    return tuple(((n.label, round(n.centroid[0], 3), round(n.centroid[1], 3), int(n.area)) for n in nodes))

def relax_similarity_floor(match_cfg: MatchConfig) -> float:
    return match_cfg.dustbin_score if match_cfg.matching in ('sinkhorn', 'hungarian_dustbin') else match_cfg.match_threshold

def match_raw_nodes(nodes_a_raw: Sequence[Node], nodes_b_raw: Sequence[Node], image_shape: Tuple[int, int], prompts: Sequence[str], match_cfg: MatchConfig, candidate_cfg: CandidateConfig, flow: str='aggregated', graph_cfg: Optional[GraphCheckConfig]=None, neighbor_cache: Optional[Dict]=None, groups: Optional[Sequence[Tuple[Optional[str], List[Node], List[Node]]]]=None, cand_stats: Optional[Dict[str, int]]=None, debug: bool=False) -> PairOutput:
    timing = {'candidate': 0.0, 'match': 0.0, 'graph': 0.0, 'nm': 0}
    if groups is None:
        t0 = time.perf_counter()
        groups, cand = build_match_groups(nodes_a_raw, nodes_b_raw, prompts, candidate_cfg, image_shape, flow)
        timing['candidate'] = time.perf_counter() - t0
        rejected_a, rejected_b, cand_stats = (cand.rejected_a, cand.rejected_b, cand.stats)
    else:
        rejected_a, rejected_b = ([], [])
        cand_stats = cand_stats or {}
    parts, check_stats = ([], {})
    for label, na, nb in groups:
        t0 = time.perf_counter()
        res = match_nodes(na, nb, image_shape, match_cfg)
        timing['match'] += time.perf_counter() - t0
        timing['nm'] += len(na) * len(nb)
        t0 = time.perf_counter()
        if graph_cfg is not None and graph_cfg.enabled_steps:
            adj = {}
            for side, nodes in (('a', na), ('b', nb)):
                key = (side, graph_cfg.adjacency_factor, graph_cfg.max_neighbors) + _ordering_fingerprint(nodes)
                if neighbor_cache is not None and key in neighbor_cache:
                    adj[side] = neighbor_cache[key]
                else:
                    adj[side] = build_adjacency(nodes, graph_cfg)
                    if neighbor_cache is not None:
                        neighbor_cache[key] = adj[side]
            res, info = graph_structure_check(na, nb, res, image_shape, graph_cfg, match_threshold=match_cfg.match_threshold, similarity_floor=relax_similarity_floor(match_cfg), adj_a=adj['a'], adj_b=adj['b'])
            for k, v in info['stats'].items():
                check_stats[k] = check_stats.get(k, 0) + int(v)
        timing['graph'] += time.perf_counter() - t0
        parts.append((na, nb, res))
    nodes_a, nodes_b, result = concat_results(parts)
    change = change_map_from_result(nodes_a, nodes_b, result, image_shape)
    stats = {**(cand_stats or {}), **check_stats}
    return PairOutput(nodes_a, nodes_b, result, change, rejected_a, rejected_b, stats, timing)

def semantic_maps(out: PairOutput, image_shape: Tuple[int, int], class_to_idx: Dict[str, int]) -> Tuple[np.ndarray, np.ndarray]:
    h, w = (int(image_shape[0]), int(image_shape[1]))
    sem_a = np.zeros((h, w), dtype=np.uint8)
    sem_b = np.zeros((h, w), dtype=np.uint8)
    for sem, nodes in ((sem_a, out.nodes_a), (sem_b, out.nodes_b)):
        for node in sorted(nodes, key=lambda x: x.area, reverse=True):
            sem[node.mask] = class_to_idx.get(node.label, 0)
    change = out.change_map.astype(bool)
    return (np.where(change, sem_a, 0).astype(np.uint8), np.where(change, sem_b, 0).astype(np.uint8))

def _pack_nodes(nodes: Sequence[Node]) -> List[Dict]:
    packed = []
    for n in nodes:
        packed.append({'node_id': n.node_id, 'time': n.time, 'label': n.label, 'score': n.score, 'centroid': tuple(n.centroid), 'area': n.area, 'feat': None if n.feat is None else np.asarray(n.feat, dtype=np.float32), 'shape': tuple(n.mask.shape), 'bits': np.packbits(n.mask.astype(bool).ravel())})
    return packed

def _unpack_nodes(packed: Sequence[Dict]) -> List[Node]:
    nodes = []
    for d in packed:
        h, w = d['shape']
        mask = np.unpackbits(d['bits'], count=h * w).reshape(h, w).astype(bool)
        nodes.append(Node(d['node_id'], d['time'], d['label'], mask, d['score'], d['centroid'], d['area'], d['feat']))
    return nodes

class NodeCache:
    META_NAME = 'cache_meta.json'

    def __init__(self, cache_dir: str, signature: Dict):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        sig = json.loads(json.dumps(signature))
        meta_path = self.cache_dir / self.META_NAME
        if meta_path.exists():
            old = json.loads(meta_path.read_text(encoding='utf-8'))
            if old != sig:
                raise ValueError(f'缓存目录 {self.cache_dir} 是用不同的 SAM 3 设置生成的：\n  缓存: {old}\n  当前: {sig}\n请换一个 --cache-dir，或删除该目录后重跑。')
        else:
            meta_path.write_text(json.dumps(sig, ensure_ascii=False, indent=2), encoding='utf-8')

    def _path(self, name: str) -> Path:
        return self.cache_dir / f'{Path(name).stem}.pkl.gz'

    def load(self, name: str) -> Optional[Tuple[List[Node], List[Node]]]:
        path = self._path(name)
        if not path.exists():
            return None
        with gzip.open(path, 'rb') as f:
            data = pickle.load(f)
        return (_unpack_nodes(data['a']), _unpack_nodes(data['b']))

    def save(self, name: str, nodes_a: Sequence[Node], nodes_b: Sequence[Node]) -> None:
        path = self._path(name)
        tmp = path.with_suffix('.tmp')
        with gzip.open(tmp, 'wb', compresslevel=3) as f:
            pickle.dump({'a': _pack_nodes(nodes_a), 'b': _pack_nodes(nodes_b)}, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)

class GraphCDPipeline:

    def __init__(self, sam3_checkpoint: str, prompts: Sequence[str], match_cfg: Optional[MatchConfig]=None, candidate_cfg: Optional[CandidateConfig]=None, graph_cfg: Optional[GraphCheckConfig]=None, device: str='cuda', resolution: int=1008, confidence_threshold: float=0.5, feature_key: Optional[str]='backbone_fpn', flow: str='aggregated', cache_dir: Optional[str]=None, window_size: int=0, window_stride: int=0, merge_iou: float=0.5, merge_containment: float=0.8, merge_prompts: bool=True):
        if not prompts:
            raise ValueError('至少需要一个开放词汇提示词')
        if flow not in FLOWS:
            raise ValueError(f'flow 必须是 {FLOWS} 之一，收到 {flow!r}')
        self.sam3_checkpoint = sam3_checkpoint
        self.prompts = list(prompts)
        self.match_cfg = match_cfg or MatchConfig()
        self.candidate_cfg = candidate_cfg or CandidateConfig()
        self.graph_cfg = graph_cfg or GraphCheckConfig()
        self.device = device
        self.resolution = resolution
        self.confidence_threshold = confidence_threshold
        self.feature_key = feature_key
        self.flow = flow
        self.window_size = int(window_size)
        self.window_stride = int(window_stride)
        self.merge_iou = float(merge_iou)
        self.merge_containment = float(merge_containment)
        self.merge_prompts = bool(merge_prompts)
        self._segmenter: Optional[Sam3Segmenter] = None
        self._neighbors: Dict = {}
        self.model_load_seconds: Optional[float] = None
        self.last_sam3_seconds: Optional[float] = None
        self.cache = NodeCache(cache_dir, self.sam3_signature()) if cache_dir else None

    def sam3_signature(self) -> Dict:
        return {'checkpoint': Path(self.sam3_checkpoint).name, 'prompts': self.prompts, 'resolution': self.resolution, 'confidence_threshold': self.confidence_threshold, 'feature_key': self.feature_key, 'window_size': self.window_size, 'window_stride': self.window_stride, 'merge_iou': self.merge_iou, 'merge_containment': self.merge_containment, 'merge_prompts': self.merge_prompts}

    @property
    def segmenter(self) -> Sam3Segmenter:
        if self._segmenter is None:
            t0 = time.perf_counter()
            self._segmenter = Sam3Segmenter(checkpoint_path=self.sam3_checkpoint, device=self.device, resolution=self.resolution, confidence_threshold=self.confidence_threshold, window_size=self.window_size, window_stride=self.window_stride, merge_iou=self.merge_iou, merge_containment=self.merge_containment, merge_prompts=self.merge_prompts)
            self.model_load_seconds = time.perf_counter() - t0
        return self._segmenter

    def extract_nodes(self, image: np.ndarray, time: str) -> List[Node]:
        if self.window_size and self.window_size > 0:
            return self.segmenter.segment_windowed_nodes(image, self.prompts, time, self.feature_key, base_label=self.prompts[0] if self.merge_prompts else None)
        _, results = self.segmenter.segment_with_prompts(image, self.prompts)
        nodes: List[Node] = []
        for res in results:
            nodes.extend(build_nodes(res['masks'], res['scores'], res['prompt'], res['backbone_out'], time, self.feature_key))
        return nodes

    def get_raw_nodes(self, image_a: np.ndarray, image_b: np.ndarray, name: Optional[str]=None) -> Tuple[List[Node], List[Node]]:
        self.last_sam3_seconds = None
        if self.cache is not None and name is not None:
            cached = self.cache.load(name)
            if cached is not None:
                return cached
        loaded_before = self.model_load_seconds is not None
        t0 = time.perf_counter()
        nodes_a = self.extract_nodes(image_a, 't1')
        nodes_b = self.extract_nodes(image_b, 't2')
        elapsed = time.perf_counter() - t0
        if not loaded_before and self.model_load_seconds is not None:
            elapsed -= self.model_load_seconds
        self.last_sam3_seconds = elapsed
        if self.cache is not None and name is not None:
            self.cache.save(name, nodes_a, nodes_b)
        return (nodes_a, nodes_b)

    def prepare(self, nodes_a_raw: Sequence[Node], nodes_b_raw: Sequence[Node], image_shape: Tuple[int, int], candidate_cfg: Optional[CandidateConfig]=None) -> Tuple[List[Tuple[Optional[str], List[Node], List[Node]]], CandidateOutput]:
        return build_match_groups(nodes_a_raw, nodes_b_raw, self.prompts, candidate_cfg or self.candidate_cfg, image_shape, self.flow)

    def match_prepared(self, groups: Sequence[Tuple[Optional[str], List[Node], List[Node]]], image_shape: Tuple[int, int], match_cfg: Optional[MatchConfig]=None, graph_cfg: Optional[GraphCheckConfig]=None, cand_stats: Optional[Dict[str, int]]=None, rejected: Optional[Tuple[Sequence[Node], Sequence[Node]]]=None) -> PairOutput:
        out = match_raw_nodes([], [], image_shape, self.prompts, match_cfg or self.match_cfg, self.candidate_cfg, self.flow, graph_cfg or self.graph_cfg, self._neighbors, groups=groups, cand_stats=cand_stats)
        if rejected is not None:
            out.rejected_a, out.rejected_b = (list(rejected[0]), list(rejected[1]))
        return out

    def match_raw(self, nodes_a_raw: Sequence[Node], nodes_b_raw: Sequence[Node], image_shape: Tuple[int, int], match_cfg: Optional[MatchConfig]=None, candidate_cfg: Optional[CandidateConfig]=None, graph_cfg: Optional[GraphCheckConfig]=None) -> PairOutput:
        t0 = time.perf_counter()
        groups, cand = self.prepare(nodes_a_raw, nodes_b_raw, image_shape, candidate_cfg)
        t_cand = time.perf_counter() - t0
        out = self.match_prepared(groups, image_shape, match_cfg, graph_cfg, cand.stats, (cand.rejected_a, cand.rejected_b))
        out.timing['candidate'] = t_cand
        return out

    def infer_pair_details(self, image_a: np.ndarray, image_b: np.ndarray, name: Optional[str]=None) -> PairOutput:
        if image_a.shape[:2] != image_b.shape[:2]:
            raise ValueError(f'双时相影像尺寸不一致: {image_a.shape} vs {image_b.shape}')
        nodes_a_raw, nodes_b_raw = self.get_raw_nodes(image_a, image_b, name)
        out = self.match_raw(nodes_a_raw, nodes_b_raw, image_a.shape[:2])
        out.timing['sam3'] = self.last_sam3_seconds
        out.timing['raw_nodes'] = len(nodes_a_raw) + len(nodes_b_raw)
        return out

    def infer_pair(self, image_a: np.ndarray, image_b: np.ndarray, name: Optional[str]=None) -> np.ndarray:
        return self.infer_pair_details(image_a, image_b, name).change_map

    def infer_pair_semantic(self, image_a: np.ndarray, image_b: np.ndarray, class_to_idx: Dict[str, int], name: Optional[str]=None) -> Tuple[np.ndarray, np.ndarray]:
        out = self.infer_pair_details(image_a, image_b, name)
        return semantic_maps(out, image_a.shape[:2], class_to_idx)
