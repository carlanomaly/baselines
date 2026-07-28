"""Evaluate a pretrained Mask4Former checkpoint on the CarlAnomaly test set (LiDAR),
scored as an anomaly detector via per-point MaxLogit-style confidence.

For each point, the anomaly score is the negative panoptic confidence
(``-max_q class_conf_q * mask_conf_q``, over the model's 100 queries) — the
same ``-max_c logits`` MaxLogit convention used by the other baselines, adapted
to Mask4Former's query-based (Mask2Former-style) output instead of a per-point
classifier. Point AUROC/AUPR/FPR95 are pooled over every point in the test
split, not averaged per frame.

The same forward pass also yields in-distribution segmentation-quality
metrics (mIoU, overall accuracy, single-scan Panoptic Quality) against
ground truth already present in the point clouds (``object_tag``/
``object_id``) — see ``quality_metrics.py`` and the ``"quality"`` key of
``results.json``. This is a model-quality sanity check, unrelated to the
anomaly-detection scores above.

Model code is vendored from https://github.com/YilmazKadir/Mask4Former (MIT
license) at ``baselines/_vendor/mask4former/`` — see that directory's
``NOTICE.md`` for provenance. The checkpoint itself is fetched separately via
``download_checkpoints.sh`` (too large to commit to git).

The checkpoint was trained on 2-sweep concatenated LiDAR input (a ``time``
feature distinguishing frame t-1 vs t). This script uses single-frame
inference (``time=0`` always) for simplicity — a mild distribution shift from
training, not a bug. If scores look degenerate, concatenating the previous
frame (see ``scripts/ego_pose.py`` in the Mask4Former repo) is the fix.

Usage:
    python baselines/lidar_panoptic/evaluate.py [--gpu 0]
"""

from __future__ import annotations

import argparse
import json
import pprint
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from carlanomaly.index import ScenarioIndex
from carlanomaly.datasets.pointcloud import PointCloudDataset
from carlanomaly.datasets import WithIdentifiers
from carlanomaly.evaluator import (
    PointEvaluator,
    SensorEvaluator,
    TimestepEvaluator,
    ScenarioEvaluator,
)

from baselines.lidar_panoptic.quality_metrics import (
    SemanticEvaluator,
    PanopticQualityEvaluator,
    raw_tag_to_class_id,
)

DEFAULT_DATA_ROOT = Path("./data")
_HERE = Path(__file__).resolve().parent
CHECKPOINT_DIR = _HERE / "checkpoints"
_VENDOR_DIR = _HERE.parents[0] / "_vendor" / "mask4former"

# The vendored model code's own internal imports (`from models.xxx import
# yyy`, `from datasets.collate import voxelize`) expect `models`/`datasets`
# to be top-level importable packages, so we point sys.path at the vendored
# root once here (imported first by anything that needs the model).
sys.path.insert(0, str(_VENDOR_DIR))
from models.res16unet import Res16UNet34C  # noqa: E402
from models.mask4former import Mask4Former  # noqa: E402
from datasets.collate import voxelize  # noqa: E402

VOXEL_SIZE = 0.05  # matches mask4former/conf/data/carla.yaml

# Architecture args read directly off the checkpoint's state_dict shapes; no
# hydra config composition needed to load the model.
BACKBONE_KWARGS = dict(
    in_channels=2, out_channels=26,
    planes=[32, 64, 128, 256, 256, 128, 96, 96],
    layers=[2, 3, 4, 6, 2, 2, 2, 2],
    init_dim=32, conv1_kernel_size=3, bn_momentum=0.02,
)
MODEL_KWARGS = dict(
    num_queries=100, num_heads=8, num_decoders=3, num_levels=4,
    sample_sizes=[4000, 8000, 16000, 32000], mask_dim=128,
    dim_feedforward=1024, num_labels=26,
)


class EvalDataset(Dataset):
    """Wraps raw LiDAR point clouds, pre-voxelized for Mask4Former. Anomaly
    labels are loaded by the evaluators themselves."""

    def __init__(self, index: ScenarioIndex) -> None:
        self._index = index

    @property
    def index(self) -> ScenarioIndex:
        return self._index

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> dict:
        rec, _ = self._index[idx]
        frame_id = self._index.timesteps_for(idx)[0]

        pc_path = rec.path / "pointclouds" / f"{frame_id:06d}.feather"
        df = pd.read_feather(
            pc_path, columns=["x", "y", "z", "cos_inc_angle", "object_tag", "object_id"],
        )
        xyz = df[["x", "y", "z"]].values.astype(np.float32)
        intensity = df["cos_inc_angle"].values.astype(np.float32)[:, None]

        # time=0: single-frame inference (see module docstring caveat).
        time = np.zeros((len(xyz), 1), dtype=np.float32)
        distance = np.linalg.norm(xyz - xyz.mean(0), axis=1, keepdims=True).astype(np.float32)
        wide = np.hstack([xyz, time, intensity, distance])  # (N, 6)
        placeholder_labels = np.zeros((len(xyz), 2), dtype=np.int64)  # voxelize() needs a labels arg, unused here

        sample_c, sample_f, _, inverse_map = voxelize(xyz, wide, placeholder_labels, VOXEL_SIZE)

        return {
            "coords": sample_c,                 # (M, 3) int voxel grid coords
            "raw_coordinates": sample_f[:, :4],  # (M, 4) xyz + time
            "features": sample_f[:, 4:],         # (M, 2) intensity + distance
            "inverse_map": torch.from_numpy(inverse_map.astype(np.int64)),
            "n_points": len(xyz),
            # per-point ground truth (original resolution, not voxelized), for
            # quality_metrics.py's mIoU/accuracy/PQ, not used by anomaly scoring.
            "gt_tag": df["object_tag"].values.astype(np.int64),
            "gt_instance": df["object_id"].values.astype(np.int64),
        }


def eval_collate(batch: list[dict]) -> dict:
    """One frame per batch: each frame has its own voxel grid, so we don't
    pad/stack multiple frames together."""
    assert len(batch) == 1, "lidar_panoptic processes one frame at a time"
    b = batch[0]
    d = b["data"]
    coords = d["coords"]
    batch_coords = torch.hstack(
        [torch.zeros(len(coords), 1, dtype=coords.dtype), coords]
    ).int()
    return {
        "batch_coords": batch_coords,
        "raw_coordinates": d["raw_coordinates"],
        "features": d["features"],
        "inverse_map": d["inverse_map"],
        "scenario_id": b["scenario_id"],
        "timestep_id": int(b["timesteps"][0]),
        "gt_tag": d["gt_tag"],
        "gt_instance": d["gt_instance"],
    }


def build_model(ckpt: dict) -> Mask4Former:
    backbone = Res16UNet34C(**BACKBONE_KWARGS)
    model = Mask4Former(backbone, **MODEL_KWARGS)
    model.load_state_dict(
        {k[len("model."):]: v for k, v in ckpt["state_dict"].items() if k.startswith("model.")}
    )
    return model


def _forward(model: Mask4Former, batch: dict, device: torch.device) -> tuple[dict, torch.Tensor]:
    """Runs the model once; returns its raw output dict and the inverse_map
    (voxel -> original point index) needed to project any per-voxel result
    back to per-point resolution."""
    batch_coords = batch["batch_coords"].to(device, non_blocking=True)
    raw_coordinates = batch["raw_coordinates"].to(device, non_blocking=True)
    features = batch["features"].to(device, non_blocking=True)
    inverse_map = batch["inverse_map"].to(device, non_blocking=True)
    out = model(batch_coords, features, raw_coordinates, device, is_eval=True)
    return out, inverse_map


def compute_scores_and_predictions(
    model: Mask4Former, batch: dict, device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One forward pass -> per-point (anomaly_score, semantic_class_id,
    instance_id), all at original point resolution.

    ``anomaly_score`` is the negative panoptic confidence
    (``-max_q class_conf_q * mask_conf_q``, over the model's 100 queries) —
    the same ``-max_c logits`` MaxLogit convention used by the other
    baselines, adapted to Mask4Former's query-based (Mask2Former-style)
    output instead of a per-point classifier.

    ``semantic_class_id`` is in [0, 26) (Mask4Former's class ids).
    ``instance_id`` is the winning query index + 1 (>=1, unique per frame);
    meaningless for "stuff" classes — see ``quality_metrics.STUFF_CLASS_IDS``.
    Used by ``quality_metrics.py``'s mIoU/accuracy/PQ evaluators.
    """
    out, inverse_map = _forward(model, batch, device)

    probs = out["pred_logits"][0].softmax(-1)[:, :-1]  # (100, 26), drop no-object
    class_conf, classes = probs.max(dim=1)              # (100,) each
    fg_conf = out["pred_masks"][0].sigmoid()            # (num_voxels, 100)
    conf_per_voxel, ins_voxel = (class_conf[None, :] * fg_conf).max(dim=1)
    sem_voxel = classes[ins_voxel]

    point_scores = -conf_per_voxel[inverse_map]      # (N,)
    sem_pred = sem_voxel[inverse_map]                # (N,)
    ins_pred = (ins_voxel + 1)[inverse_map]          # (N,)
    return point_scores, sem_pred, ins_pred


def compute_point_scores(model: Mask4Former, batch: dict, device: torch.device) -> torch.Tensor:
    """Per-point negative panoptic confidence for one frame (see module
    docstring). Reused by ``multimodal/detectors.py`` for its point detector."""
    point_scores, _, _ = compute_scores_and_predictions(model, batch, device)
    return point_scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--checkpoint", type=str, default=str(CHECKPOINT_DIR / "mask4former_carla.ckpt"))
    parser.add_argument("--data-root", type=str, default=str(DEFAULT_DATA_ROOT),
                        help="dataset root (contains train/ and test/); created on download")
    parser.add_argument("--no-download", dest="download", action="store_false",
                        help="do not auto-download missing dataset parts")
    parser.set_defaults(download=True)
    parser.add_argument("--sample-stride", type=int, default=1,
                        help="evaluate every Nth frame of the test index (for a quick preview "
                             "run before committing to the full, slower evaluation)")
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise SystemExit(
            f"Checkpoint not found: {ckpt_path}\n"
            f"Download the pretrained baselines with ./download_checkpoints.sh, "
            f"or pass --checkpoint."
        )
    print(f"Loading checkpoint from {ckpt_path}", flush=True)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    model = build_model(ckpt)
    model = model.to(device).eval()

    print("Building dataset index …", flush=True)
    index = PointCloudDataset(root=args.data_root, split="test", clip_len=1, stride=1,
                              download=args.download).index

    eval_ds = WithIdentifiers(EvalDataset(index))
    if args.sample_stride > 1:
        sample_indices = list(range(0, len(eval_ds), args.sample_stride))
        eval_ds = torch.utils.data.Subset(eval_ds, sample_indices)
        print(f"Evaluating on {len(eval_ds)} frames (every {args.sample_stride}th of "
              f"{len(index)})", flush=True)
    else:
        print(f"Evaluating on {len(eval_ds)} frames", flush=True)
    loader = DataLoader(
        eval_ds,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=eval_collate,
        prefetch_factor=6,
        persistent_workers=True,
    )

    point_eval = PointEvaluator()
    sensor_eval = SensorEvaluator(sensor="lidar")
    timestep_eval = TimestepEvaluator()
    scenario_eval = ScenarioEvaluator()
    semantic_eval = SemanticEvaluator()
    panoptic_eval = PanopticQualityEvaluator()
    frame_scores_gpu: list[torch.Tensor] = []  # deferred to one D2H after the loop
    frame_sids: list[str] = []
    frame_fids: list[int] = []

    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating", unit="frame"):
            point_scores, sem_pred, ins_pred = compute_scores_and_predictions(model, batch, device)

            sid = batch["scenario_id"]
            fid = batch["timestep_id"]

            point_eval.update([point_scores], [sid], [fid])

            frame_scores_gpu.append(point_scores.max())
            frame_sids.append(sid)
            frame_fids.append(fid)

            gt_class = raw_tag_to_class_id(batch["gt_tag"])
            valid = gt_class >= 0  # drops ignored classes (Unlabeled/Sky/Other)
            sem_pred_np = sem_pred.cpu().numpy()[valid]
            ins_pred_np = ins_pred.cpu().numpy()[valid]
            gt_class = gt_class[valid]
            gt_instance = batch["gt_instance"][valid]

            semantic_eval.update(sem_pred_np, gt_class)
            panoptic_eval.update(sem_pred_np, ins_pred_np, gt_class, gt_instance)

    frame_scores = torch.stack(frame_scores_gpu).cpu().tolist()  # one D2H for all frames
    sensor_eval.update(frame_scores, frame_sids, frame_fids)
    timestep_eval.update(frame_scores, frame_sids, frame_fids)

    for sid, score in sensor_eval.max_per_scenario().items():
        scenario_eval.update(score, sid)

    results = {
        "point": point_eval.compute(),
        "sensor": sensor_eval.compute(),
        "timestep": timestep_eval.compute(),
        "scenario": scenario_eval.compute(),
        "quality": {**semantic_eval.compute(), **panoptic_eval.compute()},
    }

    print("\n" + "=" * 60)
    print("Mask4Former (panoptic-confidence MaxLogit) Baseline Results")
    print("=" * 60)
    pprint.pprint(results, width=80)

    out_path = _HERE / "results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out_path}", flush=True)

    out_dir = _HERE
    sensor_eval.to_dataframe().to_feather(out_dir / "scores_sensor.feather")
    timestep_eval.to_dataframe().to_feather(out_dir / "scores_timestep.feather")
    scenario_eval.to_dataframe().to_feather(out_dir / "scores_scenario.feather")
    print(f"Score DataFrames saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
