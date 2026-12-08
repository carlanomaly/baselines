"""Evaluate the Mask2Former + RbA baseline on the CarlAnomaly test set (front camera).

For each pixel the anomaly score defaults to **RbA** (Nayal et al., ICCV 2023),
``-Σ_k tanh f_k``, where ``f_k`` is Mask2Former's per-pixel score for known
class ``k``; higher means more anomalous. ``--score maxlogit`` applies the older
MaxLogit rule to the same semantic map, which — together with
``rgb_deeplabv3``'s DeepLabV3 numbers — separates the effect of the backbone
from the effect of the scoring rule.

``--zero-shot`` scores with the published Cityscapes weights instead of a
CarlAnomaly checkpoint. RbA sums over whichever known classes a model has, so
this needs no taxonomy mapping; the gap to the in-domain run measures the
sim-to-real gap directly. Closed-set mIoU is skipped in that mode, since the
19 Cityscapes classes do not correspond to CarlAnomaly's 29.

Usage:
    python baselines/rgb_mask2former/evaluate.py --gpu 0 --data-root carlanomaly
    python baselines/rgb_mask2former/evaluate.py --gpu 0 --data-root carlanomaly --zero-shot
"""

from __future__ import annotations

import argparse
import json
import pprint
from pathlib import Path

import torch
import torch.nn.functional as F
from carlanomaly.datasets import WithIdentifiers, carlanomaly_collate_fn
from carlanomaly.datasets.rgb import RGBDataset
from carlanomaly.datasets.segmentation import SegmentationDataset
from carlanomaly.evaluator import (
    PixelEvaluator,
    ScenarioEvaluator,
    SensorEvaluator,
    TimestepEvaluator,
)
from carlanomaly.index import ScenarioIndex
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms.functional import normalize
from tqdm import tqdm

from baselines.rgb_mask2former.model import (
    DEFAULT_PRETRAINED,
    SCORE_FNS,
    build_model,
    semantic_map,
)

DEFAULT_DATA_ROOT = Path("./data")
_HERE = Path(__file__).resolve().parent
CHECKPOINT_DIR = _HERE / "checkpoints"

TARGET_H, TARGET_W = 540, 960
ORIG_H, ORIG_W = 1080, 1920

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class EvalDataset(Dataset):
    """Wraps RGB (+ segmentation, when scoring closed-set mIoU) for evaluation.

    Anomaly labels are loaded by the evaluators themselves. ``class_map=None``
    skips the segmentation branch entirely, which is what ``--zero-shot`` needs.
    """

    def __init__(self, rgb_ds: RGBDataset, class_map: dict[int, int] | None) -> None:
        self._index = rgb_ds.index
        self._rgb = rgb_ds
        if class_map is None:
            self._seg = None
            self._class_lut = None
        else:
            self._seg = SegmentationDataset(index=self._index, direction="front", download=False)
            lut = torch.zeros(256, dtype=torch.long)
            for orig, contiguous in class_map.items():
                lut[int(orig)] = contiguous
            self._class_lut = lut

    @property
    def index(self) -> ScenarioIndex:
        return self._index

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> dict:
        rgb = self._rgb[idx].squeeze(0)
        rgb = F.interpolate(
            rgb.unsqueeze(0),
            size=(TARGET_H, TARGET_W),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)
        # Mask2Former expects ImageNet-normalized input; RGBDataset already
        # yields [0, 1] floats, so only the mean/std step is left to apply.
        rgb = normalize(rgb, IMAGENET_MEAN, IMAGENET_STD)

        if self._seg is None:
            return {"rgb": rgb}

        seg = self._seg[idx]["semantic"].squeeze(0)  # (H, W) original res
        seg = (
            F.interpolate(
                seg.float().unsqueeze(0).unsqueeze(0),
                size=(TARGET_H, TARGET_W),
                mode="nearest",
            )
            .squeeze(0)
            .squeeze(0)
            .long()
        )
        return {"rgb": rgb, "seg_labels": self._class_lut[seg]}


_REDUCE = {
    "max": lambda x: x.amax(dim=(-1, -2)),
    "mean": lambda x: x.mean(dim=(-1, -2)),
    "min": lambda x: x.amin(dim=(-1, -2)),
}


def compute_pixel_scores(
    model: torch.nn.Module,
    images: torch.Tensor,
    score: str = "rba",
) -> torch.Tensor:
    """Full-resolution per-pixel anomaly scores ``(B, ORIG_H, ORIG_W)``.

    Reused by ``multimodal/detectors.py`` for its segmentation detector. ``main``
    below inlines the same two steps so it can also take the closed-set argmax
    off the semantic map without a second forward pass.
    """
    sem = semantic_map(model(pixel_values=images), (TARGET_H, TARGET_W))
    return _to_full_res(SCORE_FNS[score](sem))


def _to_full_res(scores: torch.Tensor) -> torch.Tensor:
    """Upsample ``(B, H, W)`` scores to the resolution the GT masks live at.

    ``PixelEvaluator`` reads masks at 1080x1920 and flattens both sides without
    a shape check, so a score map at any other resolution silently misaligns.
    """
    return F.interpolate(
        scores.unsqueeze(1),
        size=(ORIG_H, ORIG_W),
        mode="bilinear",
        align_corners=False,
    ).squeeze(1)


def _confusion_matrix(
    pred: torch.Tensor, target: torch.Tensor, num_classes: int, ignore_index: int = 0
) -> torch.Tensor:
    mask = target != ignore_index
    idx = num_classes * target[mask] + pred[mask]
    return torch.bincount(idx, minlength=num_classes**2).reshape(num_classes, num_classes)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(CHECKPOINT_DIR / "mask2former_swin_l_full.pt"),
        help="default: the Swin-L checkpoint behind the paper's results",
    )
    parser.add_argument(
        "--score",
        type=str,
        default="rba",
        choices=sorted(SCORE_FNS),
        help="rba (default) or the MaxLogit rule on the same semantic map",
    )
    parser.add_argument(
        "--zero-shot",
        action="store_true",
        help="score with the published Cityscapes weights instead of a CarlAnomaly checkpoint; skips closed-set mIoU",
    )
    parser.add_argument(
        "--pretrained",
        type=str,
        default=DEFAULT_PRETRAINED,
        help="HuggingFace model id; for a CarlAnomaly checkpoint this only "
        "selects the architecture (the checkpoint's own id wins if stored)",
    )
    parser.add_argument("--limit", type=int, default=None, help="evaluate only the first N frames (smoke test)")
    parser.add_argument(
        "--out-suffix", type=str, default="", help="suffix for results.json / score feathers, e.g. '_zeroshot'"
    )
    parser.add_argument("--reduction", type=str, default="max", choices=["max", "mean", "min"])
    parser.add_argument(
        "--data-root",
        type=str,
        default=str(DEFAULT_DATA_ROOT),
        help="dataset root (contains train/ and test/); created on download",
    )
    parser.add_argument("--download", action="store_true", help="download missing dataset parts into --data-root first")
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    if args.zero_shot:
        print(f"Zero-shot: loading published weights {args.pretrained}", flush=True)
        model = build_model(num_classes=0, pretrained=args.pretrained, zero_shot=True)
        num_classes = model.config.num_labels
        class_map = None
        print(f"Model has {num_classes} Cityscapes classes; closed-set mIoU skipped", flush=True)
    else:
        ckpt_path = Path(args.checkpoint)
        if not ckpt_path.exists():
            raise SystemExit(
                f"Checkpoint not found: {ckpt_path}\n"
                f"The rgb_mask2former baseline has no published checkpoint — train it "
                f"with train.py first, or pass --zero-shot to score with Cityscapes weights."
            )
        print(f"Loading checkpoint from {ckpt_path}", flush=True)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        num_classes = ckpt["num_classes"]
        class_map = ckpt["class_map"]
        pretrained = ckpt.get("pretrained", args.pretrained)
        print(f"Model has {num_classes} classes (arch: {pretrained})", flush=True)

        model = build_model(num_classes, pretrained=pretrained)
        state_dict = {k.removeprefix("_orig_mod."): v for k, v in ckpt["model_state_dict"].items()}
        model.load_state_dict(state_dict)

    model = model.to(device).eval()

    print("Building dataset index …", flush=True)
    rgb_ds = RGBDataset(
        root=args.data_root, split="test", direction="front", clip_len=1, stride=1, download=args.download
    )
    eval_ds = WithIdentifiers(EvalDataset(rgb_ds, class_map))
    if args.limit is not None:
        eval_ds = torch.utils.data.Subset(eval_ds, range(min(args.limit, len(eval_ds))))
    print(f"Evaluating on {len(eval_ds)} frames", flush=True)

    loader = DataLoader(
        eval_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=carlanomaly_collate_fn,
        prefetch_factor=4,
        persistent_workers=args.num_workers > 0,
    )

    pixel_eval = PixelEvaluator(sensor="front")
    sensor_eval = SensorEvaluator(sensor="front")
    timestep_eval = TimestepEvaluator()
    scenario_eval = ScenarioEvaluator()
    reduce = _REDUCE[args.reduction]
    score_fn = SCORE_FNS[args.score]
    conf = torch.zeros(num_classes, num_classes, dtype=torch.long, device=device)
    frame_scores_gpu: list[torch.Tensor] = []  # deferred to one D2H after the loop
    frame_sids: list[str] = []
    frame_fids: list[int] = []

    with torch.no_grad():
        for batch in tqdm(loader, desc=f"Evaluating ({args.score})", unit="batch"):
            images = batch["data"]["rgb"].to(device, non_blocking=True)
            scenario_ids = batch["scenario_id"]
            timestep_ids = batch["timesteps"][:, 0].tolist()

            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                outputs = model(pixel_values=images)
            # tanh/sum over K are precision-sensitive; do the scoring in fp32.
            outputs.class_queries_logits = outputs.class_queries_logits.float()
            outputs.masks_queries_logits = outputs.masks_queries_logits.float()
            sem = semantic_map(outputs, (TARGET_H, TARGET_W))  # (B, K, H, W)

            if class_map is not None:
                seg_labels = batch["data"]["seg_labels"].to(device, non_blocking=True)
                conf += _confusion_matrix(
                    sem.argmax(dim=1).reshape(-1),
                    seg_labels.reshape(-1),
                    num_classes,
                )

            pixel_scores = _to_full_res(score_fn(sem))
            pixel_eval.update(pixel_scores, scenario_ids, timestep_ids)

            frame_scores_gpu.append(reduce(pixel_scores))  # stays on GPU
            frame_sids.extend(scenario_ids)
            frame_fids.extend(timestep_ids)

    frame_scores = torch.cat(frame_scores_gpu).cpu().tolist()  # one D2H for all batches
    sensor_eval.update(frame_scores, frame_sids, frame_fids)
    timestep_eval.update(frame_scores, frame_sids, frame_fids)

    for sid, score in sensor_eval.max_per_scenario().items():
        scenario_eval.update(score, sid)

    results = {
        "pixel": pixel_eval.compute(),
        "sensor": sensor_eval.compute(),
        "timestep": timestep_eval.compute(),
        "scenario": scenario_eval.compute(),
    }

    if class_map is not None:
        tp = conf.diag()
        iou = tp.float() / (conf.sum(1) + conf.sum(0) - tp + 1e-9).float()
        valid = conf.sum(1) > 0
        results["segmentation"] = {
            "miou": iou[valid].mean().item(),
            "oa": tp.sum().item() / (conf.sum().item() + 1e-9),
        }

    results["_config"] = {
        "score": args.score,
        "zero_shot": args.zero_shot,
        "pretrained": args.pretrained if args.zero_shot else pretrained,
        "n_frames": len(eval_ds),
    }

    print("\n" + "=" * 60)
    print(f"Mask2Former ({args.score.upper()}) Baseline Results{' — zero-shot Cityscapes' if args.zero_shot else ''}")
    print("=" * 60)
    pprint.pprint(results, width=80)

    out_path = _HERE / f"results{args.out_suffix}.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out_path}")

    sfx = args.out_suffix
    sensor_eval.to_dataframe().to_feather(_HERE / f"scores_sensor{sfx}.feather")
    timestep_eval.to_dataframe().to_feather(_HERE / f"scores_timestep{sfx}.feather")
    scenario_eval.to_dataframe().to_feather(_HERE / f"scores_scenario{sfx}.feather")
    print(f"Score DataFrames saved to {_HERE}", flush=True)


if __name__ == "__main__":
    main()
