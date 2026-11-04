"""In-distribution segmentation-quality metrics for the Mask4Former checkpoint:
mIoU, overall (semantic) accuracy, and single-scan Panoptic Quality (PQ).

These assess the model's own prediction quality against ground truth — a
sanity check on the model, separate from ``evaluate.py``'s anomaly-detection
scores.

Ground truth comes straight from ``pointclouds/*.feather``'s ``object_tag``
(CARLA semantic tag) and ``object_id`` (instance id) columns, already loaded
by ``EvalDataset``. ``LEARNING_MAP``/``CLASS_NAMES``/``STUFF_CLASS_IDS`` below
mirror the training repo's ``conf/semantic-carla.yaml`` (the config used to
produce this exact checkpoint's 26-class taxonomy) — hand-transcribed here
since it's a small, fixed lookup table, not model code:

    raw CARLA tag (0-28) --[LEARNING_MAP]--> learning id (0=ignore, else 1-26)
    --(-1)--> Mask4Former class id (0-25)

Panoptic Quality is computed per-scan and accumulated globally over the
whole evaluated split — there's no cross-frame instance association here,
consistent with ``evaluate.py``'s single-frame inference (see its module
docstring). It follows the standard formulation (Kirillov et al. 2019 /
SemanticKITTI panoptic benchmark): PQ = SQ x RQ per class, matching
predicted-to-ground-truth instances via IoU > 0.5 (a threshold that
guarantees a unique bipartite matching, so no Hungarian matching is needed).
"Stuff" classes are treated as a single instance covering all of a scan's
points of that class (the standard convention), which falls out for free
here: every point of a stuff class is assigned instance id 1 on both the
prediction and ground-truth side before matching, so the general
thing-and-stuff-unified matching code below doesn't need a special case.

Ground-truth instance id 0 (CARLA's "no owning actor", e.g. background props
baked into the map) is treated as "no valid instance" for "thing" classes —
those points still count toward semantic IoU/accuracy but are excluded from
instance matching, same as ground-truth instances below ``min_points``.
"""

from __future__ import annotations

import numpy as np

# raw CARLA object_tag -> learning id (0 = ignore: Unlabeled/Sky/Other).
LEARNING_MAP: dict[int, int] = {
    0: 0,
    1: 10,
    2: 11,
    3: 12,
    4: 13,
    5: 14,
    6: 15,
    7: 1,
    8: 16,
    9: 17,
    10: 18,
    11: 0,
    12: 2,
    13: 3,
    14: 4,
    15: 5,
    16: 6,
    17: 7,
    18: 8,
    19: 9,
    20: 19,
    21: 20,
    22: 0,
    23: 21,
    24: 22,
    25: 23,
    26: 24,
    27: 25,
    28: 26,
}
_LUT = np.zeros(max(LEARNING_MAP) + 1, dtype=np.int64)
for _raw, _learning in LEARNING_MAP.items():
    _LUT[_raw] = _learning

# Index = Mask4Former class id (0-25).
CLASS_NAMES = [
    "traffic-light",
    "pedestrian",
    "rider",
    "car",
    "truck",
    "bus",
    "train",
    "motorcycle",
    "bicycle",
    "road",
    "sidewalk",
    "building",
    "wall",
    "fence",
    "pole",
    "traffic-sign",
    "vegetation",
    "terrain",
    "static",
    "dynamic",
    "water",
    "road-line",
    "ground",
    "bridge",
    "rail-track",
    "guard-rail",
]
N_CLASSES = len(CLASS_NAMES)
STUFF_CLASS_IDS = list(range(9, N_CLASSES))  # 9-25; things are 0-8
_STUFF_MASK = np.isin(np.arange(N_CLASSES), STUFF_CLASS_IDS)

MIN_INSTANCE_POINTS = 50  # ground-truth instances smaller than this are dropped, not counted as FN
_INSTANCE_OFFSET = 2**32  # for encoding (pred_id, gt_id) pairs into one int64 key


def raw_tag_to_class_id(raw_tag: np.ndarray) -> np.ndarray:
    """CARLA ``object_tag`` -> Mask4Former class id in [0, 26), or -1 for
    ignored points (learning id 0: Unlabeled/Sky/Other)."""
    raw_tag = np.clip(raw_tag, 0, len(_LUT) - 1)
    return _LUT[raw_tag].astype(np.int64) - 1


class SemanticEvaluator:
    """Streaming confusion matrix -> per-class IoU, mIoU, overall accuracy."""

    def __init__(self, n_classes: int = N_CLASSES) -> None:
        self.n_classes = n_classes
        self._conf = np.zeros((n_classes, n_classes), dtype=np.int64)  # [pred, gt]

    def update(self, pred: np.ndarray, gt: np.ndarray) -> None:
        idx = np.stack([pred, gt])
        np.add.at(self._conf, tuple(idx), 1)

    def compute(self) -> dict:
        conf = self._conf.astype(np.float64)
        tp = conf.diagonal()
        fp = conf.sum(axis=1) - tp
        fn = conf.sum(axis=0) - tp
        present = (tp + fp + fn) > 0
        iou = tp / np.maximum(tp + fp + fn, 1e-15)
        return {
            "miou": float(iou[present].mean()) if present.any() else float("nan"),
            "overall_accuracy": float(tp.sum() / max(conf.sum(), 1.0)),
            "per_class_iou": {CLASS_NAMES[c]: float(iou[c]) for c in range(self.n_classes) if present[c]},
        }


def _match_class_instances(pred_inst: np.ndarray, gt_inst: np.ndarray) -> tuple[int, int, int, float]:
    """``pred_inst``/``gt_inst``: per-point instance ids already masked to a
    single class (0 = not this class / no valid instance). Returns
    (tp, fp, fn, summed_iou_of_matches) for that class in this frame."""
    gt_ids, gt_sizes = np.unique(gt_inst[gt_inst > 0], return_counts=True)
    keep = gt_sizes >= MIN_INSTANCE_POINTS
    gt_size_map = dict(zip(gt_ids[keep].tolist(), gt_sizes[keep].tolist()))

    pred_ids, pred_sizes = np.unique(pred_inst[pred_inst > 0], return_counts=True)
    pred_size_map = dict(zip(pred_ids.tolist(), pred_sizes.tolist()))

    if not gt_size_map and not pred_size_map:
        return 0, 0, 0, 0.0

    both = (gt_inst > 0) & (pred_inst > 0) & np.isin(gt_inst, list(gt_size_map.keys()))
    combo = pred_inst[both].astype(np.int64) + _INSTANCE_OFFSET * gt_inst[both].astype(np.int64)
    combo_ids, combo_counts = np.unique(combo, return_counts=True)

    tp = 0
    iou_sum = 0.0
    matched_gt = set()
    matched_pred = set()
    for combo_id, inter in zip(combo_ids.tolist(), combo_counts.tolist()):
        pred_id = combo_id % _INSTANCE_OFFSET
        gt_id = combo_id // _INSTANCE_OFFSET
        pred_size = pred_size_map.get(pred_id)
        gt_size = gt_size_map.get(gt_id)
        if pred_size is None or gt_size is None:
            continue
        union = pred_size + gt_size - inter
        iou = inter / union if union > 0 else 0.0
        if iou > 0.5:
            tp += 1
            iou_sum += iou
            matched_gt.add(gt_id)
            matched_pred.add(pred_id)

    fn = len(gt_size_map) - len(matched_gt)
    fp = len(pred_size_map) - len(matched_pred)
    return tp, fp, fn, iou_sum


class PanopticQualityEvaluator:
    """Accumulates single-scan Panoptic Quality across every evaluated frame."""

    def __init__(self, n_classes: int = N_CLASSES, stuff_class_ids=STUFF_CLASS_IDS) -> None:
        self.n_classes = n_classes
        self._stuff_mask = np.isin(np.arange(n_classes), stuff_class_ids)
        self.tp = np.zeros(n_classes)
        self.fp = np.zeros(n_classes)
        self.fn = np.zeros(n_classes)
        self.iou_sum = np.zeros(n_classes)

    def update(self, sem_pred: np.ndarray, ins_pred: np.ndarray, sem_gt: np.ndarray, ins_gt: np.ndarray) -> None:
        """All four arrays are per-point for one frame (already filtered to
        valid/non-ignore points). ``ins_pred`` is the model's raw per-point
        instance id (>=1, from its winning query); ``ins_gt`` is the raw
        ``object_id`` (0 = no instance)."""
        is_stuff_pred = self._stuff_mask[sem_pred]
        is_stuff_gt = self._stuff_mask[sem_gt]
        pred_inst = np.where(is_stuff_pred, 1, ins_pred)
        gt_inst = np.where(is_stuff_gt, 1, ins_gt)

        for cl in range(self.n_classes):
            pm = sem_pred == cl
            gm = sem_gt == cl
            if not pm.any() and not gm.any():
                continue
            p_inst_cl = np.where(pm, pred_inst, 0)
            g_inst_cl = np.where(gm, gt_inst, 0)
            tp, fp, fn, iou_sum = _match_class_instances(p_inst_cl, g_inst_cl)
            self.tp[cl] += tp
            self.fp[cl] += fp
            self.fn[cl] += fn
            self.iou_sum[cl] += iou_sum

    def compute(self) -> dict:
        present = (self.tp + self.fp + self.fn) > 0
        sq = self.iou_sum / np.maximum(self.tp, 1)
        rq = self.tp / np.maximum(self.tp + 0.5 * self.fp + 0.5 * self.fn, 1e-15)
        pq = sq * rq

        things_mask = present & ~self._stuff_mask
        stuff_mask = present & self._stuff_mask

        def _mean(mask: np.ndarray, arr: np.ndarray) -> float:
            return float(arr[mask].mean()) if mask.any() else float("nan")

        return {
            "pq": _mean(present, pq),
            "pq_things": _mean(things_mask, pq),
            "pq_stuff": _mean(stuff_mask, pq),
            "sq_mean": _mean(present, sq),
            "rq_mean": _mean(present, rq),
            "per_class_pq": {CLASS_NAMES[c]: float(pq[c]) for c in range(self.n_classes) if present[c]},
        }
