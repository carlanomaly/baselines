"""Evaluate the future frame prediction baseline on CarlAnomaly (front camera).

For each pixel, the anomaly score is the squared prediction error.
Pixel AUROC/AUPR/FPR95 are pooled over every pixel in the test split (all
frames, including anomaly-free ones), not averaged per frame. Frame-level score
is derived as max over all pixels by the evaluator.

Usage:
    python baselines/frame_prediction/evaluate.py [--batch-size 16] [--gpu 0]
"""

from __future__ import annotations

import argparse
import json
import math
import pprint
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from carlanomaly.index import ScenarioIndex
from carlanomaly.datasets.rgb import RGBDataset
from carlanomaly.evaluator import (
    PixelEvaluator,
    SensorEvaluator,
    ObservationEvaluator,
    ScenarioEvaluator,
)
from baselines.frame_prediction.model import UNetFFP

DEFAULT_DATA_ROOT = Path("./data")
_HERE = Path(__file__).resolve().parent
CHECKPOINT_DIR = _HERE / "checkpoints"

TARGET_H, TARGET_W = 540, 960
ORIG_H, ORIG_W = 1080, 1920


class EvalDataset(Dataset):
    """Wraps RGB clips for FFP evaluation. Anomaly labels are loaded by the
    evaluators themselves."""

    def __init__(self, index: ScenarioIndex, context_frames: int) -> None:
        self._index = index
        self._T = context_frames
        self._rgb = RGBDataset(index=index, direction="front")

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> dict:
        rec, _ = self._index[idx]
        clip = self._rgb[idx]  # (T+1, 3, H, W)

        clip_small = F.interpolate(
            clip, size=(TARGET_H, TARGET_W), mode="bilinear", align_corners=False,
        )
        context = clip_small[: self._T].reshape(-1, TARGET_H, TARGET_W)  # (3T, H, W)
        target = clip_small[self._T]  # (3, H, W)

        # The scored frame is the predicted (last) frame of the clip.
        frame_id = self._index.frames_for(idx)[self._T]

        return {
            "context": context,
            "target": target,
            "scenario_id": str(rec.path),
            "frame_id": frame_id,
        }


def eval_collate(batch: list[dict]) -> dict:
    return {
        "context": torch.stack([b["context"] for b in batch]),
        "target": torch.stack([b["target"] for b in batch]),
        "scenario_id": [b["scenario_id"] for b in batch],
        "frame_id": [b["frame_id"] for b in batch],
    }


_REDUCE = {
    "max": lambda x: x.amax(dim=(-1, -2)),
    "mean": lambda x: x.mean(dim=(-1, -2)),
    "min": lambda x: x.amin(dim=(-1, -2)),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--checkpoint", type=str, default=str(CHECKPOINT_DIR / "unet_ffp.pt"))
    parser.add_argument("--reduction", type=str, default="max", choices=["max", "mean", "min"])
    parser.add_argument("--data-root", type=str, default=str(DEFAULT_DATA_ROOT),
                        help="dataset root (contains train/ and test/); created on download")
    parser.add_argument("--no-download", dest="download", action="store_false",
                        help="do not auto-download missing dataset parts")
    parser.set_defaults(download=True)
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise SystemExit(
            f"Checkpoint not found: {ckpt_path}\n"
            f"Download the pretrained baselines with ./download_checkpoints.sh, "
            f"or train one with train.py and pass --checkpoint."
        )
    print(f"Loading checkpoint from {ckpt_path}", flush=True)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    context_frames = ckpt["context_frames"]
    print(f"Context frames: {context_frames}", flush=True)

    model = UNetFFP(context_frames=context_frames)
    state_dict = ckpt["model_state_dict"]
    state_dict = {k.removeprefix("_orig_mod."): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict)
    model = model.to(device).eval()
    model = torch.compile(model)

    clip_len = context_frames + 1
    print("Building test index …", flush=True)
    index = ScenarioIndex(args.data_root, split="test", clip_len=clip_len, stride=1,
                          download=args.download, parts=["base"])
    print(f"Evaluating on {len(index)} clips", flush=True)

    eval_ds = EvalDataset(index, context_frames)
    loader = DataLoader(
        eval_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=eval_collate,
        prefetch_factor=6,
        persistent_workers=True,
    )

    pixel_eval = PixelEvaluator(sensor="front")
    sensor_eval = SensorEvaluator(sensor="front")
    obs_eval = ObservationEvaluator()
    scenario_eval = ScenarioEvaluator()
    reduce = _REDUCE[args.reduction]
    total_mse = 0.0
    n_batches = 0
    frame_scores_gpu: list[torch.Tensor] = []  # deferred to one D2H after the loop
    frame_sids: list[str] = []
    frame_fids: list[int] = []

    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating", unit="batch"):
            context = batch["context"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)

            pred = model(context)

            total_mse += F.mse_loss(pred, target)  # GPU scalar, summed on-device
            n_batches += 1

            # Per-pixel MSE as anomaly score (mean over RGB channels)
            pixel_scores_small = (pred - target).pow(2).mean(dim=1)  # (B, H_small, W_small)

            pixel_scores = F.interpolate(
                pixel_scores_small.unsqueeze(1),
                size=(ORIG_H, ORIG_W),
                mode="bilinear",
                align_corners=False,
            ).squeeze(1)

            pixel_eval.update(pixel_scores, batch["scenario_id"], batch["frame_id"])

            frame_scores_gpu.append(reduce(pixel_scores))  # stays on GPU
            frame_sids.extend(batch["scenario_id"])
            frame_fids.extend(batch["frame_id"])

    frame_scores = torch.cat(frame_scores_gpu).cpu().tolist()  # one D2H for all batches
    sensor_eval.update(frame_scores, frame_sids, frame_fids)
    obs_eval.update(frame_scores, frame_sids, frame_fids)

    for sid, score in sensor_eval.max_per_scenario().items():
        scenario_eval.update(score, sid)

    results = {
        "pixel": pixel_eval.compute(),
        "sensor": sensor_eval.compute(),
        "observation": obs_eval.compute(),
        "scenario": scenario_eval.compute(),
    }

    avg_mse = (total_mse / max(n_batches, 1)).item()  # single D2H at end
    results["reconstruction"] = {
        "mse": avg_mse,
        "psnr": 10 * math.log10(1.0 / max(avg_mse, 1e-10)),
    }

    print("\n" + "=" * 60)
    print("FFP Baseline Results")
    print("=" * 60)
    pprint.pprint(results, width=80)

    out_path = _HERE / "results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out_path}", flush=True)

    out_dir = _HERE
    sensor_eval.to_dataframe().to_feather(out_dir / "scores_sensor.feather")
    obs_eval.to_dataframe().to_feather(out_dir / "scores_observation.feather")
    scenario_eval.to_dataframe().to_feather(out_dir / "scores_scenario.feather")
    print(f"Score DataFrames saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
