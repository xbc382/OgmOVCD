from typing import Dict, Sequence, Tuple

import numpy as np

np.seterr(divide="ignore", invalid="ignore")

class Evaluator:
    def __init__(self, num_class: int):
        self.num_class = num_class
        self.confusion_matrix = np.zeros((self.num_class,) * 2)

    def get_tp_fp_tn_fn(self):
        tp = np.diag(self.confusion_matrix)
        fp = self.confusion_matrix.sum(axis=0) - np.diag(self.confusion_matrix)
        fn = self.confusion_matrix.sum(axis=1) - np.diag(self.confusion_matrix)
        tn = np.diag(self.confusion_matrix).sum() - np.diag(self.confusion_matrix)
        return tp, fp, tn, fn

    def Precision(self):
        tp, fp, tn, fn = self.get_tp_fp_tn_fn()
        return tp / (tp + fp)

    def Recall(self):
        tp, fp, tn, fn = self.get_tp_fp_tn_fn()
        return tp / (tp + fn)

    def F1(self):
        tp, fp, tn, fn = self.get_tp_fp_tn_fn()
        precision = tp / (tp + fp)
        recall = tp / (tp + fn)
        return (2.0 * precision * recall) / (precision + recall)

    def OA(self):
        tp, fp, tn, fn = self.get_tp_fp_tn_fn()
        return (tp + tn) / (tp + fp + tn + fn)

    def Kappa(self):
        tp, fp, tn, fn = self.get_tp_fp_tn_fn()
        pre = ((tp + fp) * (tp + fn) + (tn + fn) * (fp + tn)) / (
            (tp + fp + tn + fn) * (tp + fp + tn + fn)
        )
        oa = (tp + tn) / (tp + fp + tn + fn)
        return (oa - pre) / (1 - pre)

    def Intersection_over_Union(self):
        return np.diag(self.confusion_matrix) / (
            np.sum(self.confusion_matrix, axis=1)
            + np.sum(self.confusion_matrix, axis=0)
            - np.diag(self.confusion_matrix)
        )

    @staticmethod
    def _to_2d_binary(arr: np.ndarray) -> np.ndarray:

        if arr.ndim == 3:

            arr = np.any(arr > 0, axis=2).astype(np.uint8)
        elif arr.ndim == 2:
            arr = (arr > 0).astype(np.uint8)
        else:
            raise ValueError(f"Unsupported array shape for evaluation: {arr.shape}")
        return arr

    @staticmethod
    def _to_2d_multiclass(arr: np.ndarray) -> np.ndarray:

        if arr.ndim == 2:
            return arr.astype(np.int64)
        if arr.ndim != 3:
            raise ValueError(f"Unsupported array shape for evaluation: {arr.shape}")

        if arr.shape[2] == 1:
            return arr[:, :, 0].astype(np.int64)

        if np.issubdtype(arr.dtype, np.floating) or arr.max() <= 1:
            return np.argmax(arr, axis=2).astype(np.int64)

        if arr.shape[2] >= 3 and np.array_equal(arr[:, :, 0], arr[:, :, 1]) and np.array_equal(arr[:, :, 1], arr[:, :, 2]):
            return arr[:, :, 0].astype(np.int64)

        return arr[:, :, 0].astype(np.int64)

    @staticmethod
    def _resize_nearest_2d(src: np.ndarray, out_h: int, out_w: int) -> np.ndarray:

        if src.shape == (out_h, out_w):
            return src
        if src.shape[0] == 1 and src.shape[1] == 1:
            return np.full((out_h, out_w), src[0, 0], dtype=src.dtype)

        y_idx = np.linspace(0, src.shape[0] - 1, out_h).round().astype(np.int64)
        x_idx = np.linspace(0, src.shape[1] - 1, out_w).round().astype(np.int64)
        return src[y_idx][:, x_idx]

    def add_batch(self, gt_image, pre_image):
        gt_image = np.asarray(gt_image)
        pre_image = np.asarray(pre_image)

        if self.num_class == 2:
            gt_image = self._to_2d_binary(gt_image)
            pre_image = self._to_2d_binary(pre_image)
        else:
            gt_image = self._to_2d_multiclass(gt_image)
            pre_image = self._to_2d_multiclass(pre_image)

        if gt_image.shape != pre_image.shape:
            pre_image = self._resize_nearest_2d(
                pre_image, out_h=gt_image.shape[0], out_w=gt_image.shape[1]
            )

        mask = (gt_image >= 0) & (gt_image < self.num_class)
        label = self.num_class * gt_image[mask].astype("int") + pre_image[mask]
        count = np.bincount(label, minlength=self.num_class ** 2)
        self.confusion_matrix += count.reshape(self.num_class, self.num_class)

def binary_metrics(evaluator: Evaluator) -> Dict[str, float]:

    return {
        "IoU": float(evaluator.Intersection_over_Union()[1]),
        "F1": float(evaluator.F1()[1]),
        "Precision": float(evaluator.Precision()[1]),
        "Recall": float(evaluator.Recall()[1]),
        "OA": float(evaluator.OA()[1]),
        "Kappa": float(evaluator.Kappa()[1]),
    }

AUDIT_REASONS = ("dedup", "dbscan", "recovered", "covered", "noise")
AUDIT_FIELDS = ("n", "n_on_change", "lost_px")

def decision_audit(
    nodes_a: Sequence, states_a: Sequence, nodes_b: Sequence, states_b: Sequence,
    rejected: Sequence, change_map: np.ndarray, gt_change: np.ndarray, on_change_ratio: float = 0.5,
) -> Dict[str, Dict[str, Dict[str, int]]]:

    gt_b = np.asarray(gt_change) > 0
    missed = gt_b & ~(np.asarray(change_map) > 0)
    items = []
    for nodes, states in ((nodes_a, states_a), (nodes_b, states_b)):
        for n, st in zip(nodes, states):
            if str(st) in ("recovered", "covered", "noise"):
                items.append((n, str(st)))
    for n in rejected:
        items.append((n, getattr(n, "reject_reason", "rejected")))

    out: Dict[str, Dict[str, Dict[str, int]]] = {}
    unions: Dict[Tuple[str, str], np.ndarray] = {}
    for n, reason in items:
        if n.mask is None or n.mask.shape != gt_b.shape or n.area <= 0:
            continue
        on_change = int(np.count_nonzero(n.mask & gt_b)) >= on_change_ratio * n.area
        for label in (n.label, "_all"):
            rec = out.setdefault(label, {}).setdefault(reason, {k: 0 for k in AUDIT_FIELDS})
            rec["n"] += 1
            rec["n_on_change"] += int(on_change)
            key = (label, reason)
            unions[key] = unions[key] | n.mask if key in unions else n.mask.copy()
    for (label, reason), u in unions.items():
        out[label][reason]["lost_px"] = int(np.count_nonzero(u & missed))
    return out

def merge_audit(total: Dict, part: Dict) -> None:

    for label, by_reason in part.items():
        for reason, rec in by_reason.items():
            dst = total.setdefault(label, {}).setdefault(reason, {k: 0 for k in AUDIT_FIELDS})
            for k in AUDIT_FIELDS:
                dst[k] += int(rec.get(k, 0))

def Pixel_evaluation(eva_test: Evaluator, result_name: str, PixelEva: bool = True):
    if PixelEva:
        iou = eva_test.Intersection_over_Union()
        pre = eva_test.Precision()
        recall = eva_test.Recall()
        f1 = eva_test.F1()
        oa = eva_test.OA()
        kappa = eva_test.Kappa()

        with open(result_name, "a", encoding="utf-8") as f:
            f.writelines("    (2) Pixel-level Evaluation: \n")
            f.write(f"F1: {f1[1]}\n")
            f.write(f"Pre: {pre[1]}\n")
            f.write(f"Recall: {recall[1]}\n")
            f.write(f"OA: {oa[1]}\n")
            f.write(f"Kappa: {kappa[1]}\n")
            f.write(f"IoU: {iou[1]}\n")
            f.write("\n")

        print(
            "[Test] IoU: %.4f, Precision:%.4f, Recall: %.4f, F1: %.4f"
            % (iou[1], pre[1], recall[1], f1[1])
        )

def Semantic_metrics_evaluation(
    evaluator_t1: Evaluator,
    evaluator_t2: Evaluator,
    class_names,
    result_name: str,
):

    pre = 0.5 * (evaluator_t1.Precision() + evaluator_t2.Precision())
    recall = 0.5 * (evaluator_t1.Recall() + evaluator_t2.Recall())
    f1 = 0.5 * (evaluator_t1.F1() + evaluator_t2.F1())
    iou = 0.5 * (
        evaluator_t1.Intersection_over_Union() + evaluator_t2.Intersection_over_Union()
    )

    valid_names = class_names[: len(pre)]
    changed_slice = slice(1, None) if len(pre) > 1 else slice(0, None)
    mean_pre = float(np.nanmean(pre[changed_slice]))
    mean_recall = float(np.nanmean(recall[changed_slice]))
    mean_f1 = float(np.nanmean(f1[changed_slice]))
    mean_iou = float(np.nanmean(iou[changed_slice]))

    with open(result_name, "a", encoding="utf-8") as f:
        f.write("    (2) Semantic Pixel-level Evaluation:\n")
        for idx, name in enumerate(valid_names):
            f.write(f"Precision[{name}]: {pre[idx]}\n")
            f.write(f"Recall[{name}]: {recall[idx]}\n")
            f.write(f"F1[{name}]: {f1[idx]}\n")
            f.write(f"IoU[{name}]: {iou[idx]}\n")
        f.write(f"mPrecision(changed classes): {mean_pre}\n")
        f.write(f"mRecall(changed classes): {mean_recall}\n")
        f.write(f"mF1(changed classes): {mean_f1}\n")
        f.write(f"mIoU(changed classes): {mean_iou}\n\n")

    print("[Semantic] Per-class metrics:")
    for idx, name in enumerate(valid_names):
        print(
            f"  {name:<16}: "
            f"Pre={pre[idx]:.4f}, Rec={recall[idx]:.4f}, F1={f1[idx]:.4f}, IoU={iou[idx]:.4f}"
        )
    print(
        "[Semantic] mean(changed) -> "
        f"Pre={mean_pre:.4f}, Rec={mean_recall:.4f}, F1={mean_f1:.4f}, IoU={mean_iou:.4f}"
    )

