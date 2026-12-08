"""Evaluate a pretrained Mask4Former checkpoint on the CarlAnomaly test set (LiDAR),
scored as an anomaly detector.

Per-point anomaly scores (higher = more anomalous), all from one forward pass:

- ``maxlogit``: ``-max_k f_k(x)`` on the semantic map
  ``f_k(x) = sum_q softmax(class_q)_k * sigmoid(mask_q(x))`` — the same rule
  ``rgb_mask2former`` applies to Mask2Former (``maxlogit_from_map``).
- ``rba``: ``-sum_k tanh f_k(x)`` on the same map (Rejected by All).
- ``confidence``: negative panoptic confidence
  ``-max_q max_k softmax(class_q)_k * sigmoid(mask_q(x))``, the score of the
  original (October 2026) runs.

Point AUROC/AUPR/FPR95 are pooled over every point in the test split, not
averaged per frame. Sensor/timestep scores are the max over the frame's points,
scenario scores the max over the scenario's frames.

Input window. The checkpoint was trained on 2 merged sweeps (frames t-1 and t,
ego-motion-compensated with poses reconstructed from GNSS + IMU, a ``time``
feature 0/1 marking the sweep). ``--window 2`` reproduces that input: both
scans are mapped into a common frame with :func:`ego_poses` (same convention
as the training fork's ``scripts/ego_pose.py``), concatenated (t-1 first,
time 0; t second, time 1) and centred on their mean, as in training; only the
points of frame t are scored. Frame 0 of a scenario has no predecessor and is
fed alone with time 1. ``--window 1`` is the original single-scan input
(time 0, sensor coordinates), a distribution shift from training.

The same forward pass also yields in-distribution segmentation-quality
metrics (mIoU, overall accuracy, single-scan Panoptic Quality) against
ground truth already present in the point clouds (``object_tag``/
``object_id``) — see ``quality_metrics.py`` and the ``"quality"`` key of
the results JSON. This is a model-quality sanity check, unrelated to the
anomaly-detection scores above.

Outputs, next to this script, one set per score:
``results_w{window}_{score}{out_suffix}.json`` and
``scores_{sensor,timestep,scenario}_w{window}_{score}{out_suffix}.feather``.

Multi-GPU: run one process per shard with ``--num-shards N --shard i`` (each
writes ``shards/w{window}{out_suffix}/shard_{i}.pt``), then once with
``--merge --num-shards N`` to combine them into the outputs above.

Model code is vendored from https://github.com/YilmazKadir/Mask4Former (MIT
license) at ``baselines/_vendor/mask4former/`` — see that directory's
``NOTICE.md`` for provenance. The checkpoint itself is fetched separately via
``download_checkpoints.sh`` (too large to commit to git).

Usage:
    python baselines/lidar_panoptic/evaluate.py [--gpu 0] [--window 2]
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
from carlanomaly.datasets import WithIdentifiers
from carlanomaly.datasets.pointcloud import PointCloudDataset
from carlanomaly.evaluator import (
    PointEvaluator,
    ScenarioEvaluator,
    SensorEvaluator,
    TimestepEvaluator,
)
from carlanomaly.index import ScenarioIndex
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from baselines.lidar_panoptic.quality_metrics import (
    PanopticQualityEvaluator,
    SemanticEvaluator,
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
from datasets.collate import voxelize  # noqa: E402
from models.mask4former import Mask4Former  # noqa: E402
from models.res16unet import Res16UNet34C  # noqa: E402

VOXEL_SIZE = 0.05  # matches mask4former/conf/data/carla.yaml
SCORES = ("maxlogit", "rba", "confidence")

# Architecture args read directly off the checkpoint's state_dict shapes; no
# hydra config composition needed to load the model.
BACKBONE_KWARGS = dict(
    in_channels=2,
    out_channels=26,
    planes=[32, 64, 128, 256, 256, 128, 96, 96],
    layers=[2, 3, 4, 6, 2, 2, 2, 2],
    init_dim=32,
    conv1_kernel_size=3,
    bn_momentum=0.02,
)
MODEL_KWARGS = dict(
    num_queries=100,
    num_heads=8,
    num_decoders=3,
    num_levels=4,
    sample_sizes=[4000, 8000, 16000, 32000],
    mask_dim=128,
    dim_feedforward=1024,
    num_labels=26,
)

_EARTH_RADIUS = 6378137.0


def ego_poses(scenario_path: Path) -> np.ndarray:
    """``(n_frames, 4, 4)`` sensor-to-world poses from ``gnss.feather`` +
    ``imu.feather`` (``world = R @ local + t``; pitch/roll assumed 0).

    Copy of ``reconstruct_ego_poses`` in the training fork's
    ``scripts/ego_pose.py`` (CARLA's GNSS geo-reference with lat0 = lon0 = 0,
    yaw = compass - pi/2), so evaluation merges sweeps exactly as training did.
    """
    gnss = pd.read_feather(scenario_path / "gnss.feather")
    compass = pd.read_feather(scenario_path / "imu.feather")["compass"].to_numpy()
    lat = gnss["latitude"].to_numpy()
    lon = gnss["longitude"].to_numpy()
    yaw = compass - np.pi / 2.0
    poses = np.tile(np.eye(4), (len(lat), 1, 1))
    poses[:, 0, 0] = np.cos(yaw)
    poses[:, 0, 1] = -np.sin(yaw)
    poses[:, 1, 0] = np.sin(yaw)
    poses[:, 1, 1] = np.cos(yaw)
    poses[:, 0, 3] = lon * (np.pi / 180.0) * _EARTH_RADIUS
    poses[:, 1, 3] = -lat * (np.pi / 180.0) * _EARTH_RADIUS
    poses[:, 2, 3] = gnss["altitude"].to_numpy()
    return poses


def _read_scan(rec_path: Path, frame_id: int) -> pd.DataFrame:
    return pd.read_feather(
        rec_path / "pointclouds" / f"{frame_id:06d}.feather",
        columns=["x", "y", "z", "cos_inc_angle", "object_tag", "object_id"],
    )


class EvalDataset(Dataset):
    """Wraps raw LiDAR point clouds, pre-voxelized for Mask4Former. Anomaly
    labels are loaded by the evaluators themselves.

    ``window=2`` prepends the previous scan (see module docstring); per-point
    outputs (``inverse_map``, ground truth) cover only the current scan."""

    def __init__(self, index: ScenarioIndex, window: int = 1) -> None:
        if window not in (1, 2):
            raise ValueError(f"window must be 1 or 2, got {window}")
        self._index = index
        self._window = window
        self._poses: dict[Path, np.ndarray] = {}  # per worker process

    @property
    def index(self) -> ScenarioIndex:
        return self._index

    def __len__(self) -> int:
        return len(self._index)

    def _pose(self, rec_path: Path, frame_id: int) -> np.ndarray:
        if rec_path not in self._poses:
            self._poses[rec_path] = ego_poses(rec_path)
        return self._poses[rec_path][frame_id]

    def __getitem__(self, idx: int) -> dict:
        rec, _ = self._index[idx]
        frame_id = self._index.timesteps_for(idx)[0]

        df = _read_scan(rec.path, frame_id)
        xyz = df[["x", "y", "z"]].to_numpy(np.float32)
        intensity = df["cos_inc_angle"].to_numpy(np.float32)[:, None]
        n_cur = len(xyz)

        if self._window == 1:
            # time=0: single-frame inference in sensor coordinates (the original runs).
            time = np.zeros((n_cur, 1), dtype=np.float32)
        else:
            scans = [(xyz, intensity, frame_id)]
            if frame_id > 0:
                prev = _read_scan(rec.path, frame_id - 1)
                scans.insert(
                    0,
                    (
                        prev[["x", "y", "z"]].to_numpy(np.float32),
                        prev["cos_inc_angle"].to_numpy(np.float32)[:, None],
                        frame_id - 1,
                    ),
                )
            world = []
            for pts, _, fid in scans:
                pose = self._pose(rec.path, fid)
                world.append(pts.astype(np.float64) @ pose[:3, :3].T + pose[:3, 3])
            merged = np.vstack(world)
            xyz = (merged - merged.mean(0)).astype(np.float32)  # centred as in training
            intensity = np.vstack([s[1] for s in scans])
            # current scan is always the last sweep -> time 1 (training's chunk[1])
            time = np.vstack(
                [np.full((len(s[0]), 1), float(t + 2 - len(scans)), dtype=np.float32) for t, s in enumerate(scans)]
            )

        distance = np.linalg.norm(xyz - xyz.mean(0), axis=1, keepdims=True).astype(np.float32)
        wide = np.hstack([xyz, time, intensity, distance])  # (N, 6)
        placeholder_labels = np.zeros((len(xyz), 2), dtype=np.int64)  # voxelize() needs a labels arg, unused here

        sample_c, sample_f, _, inverse_map = voxelize(xyz, wide, placeholder_labels, VOXEL_SIZE)
        inverse_map = inverse_map.reshape(-1)[len(xyz) - n_cur :]  # current scan's points only

        return {
            "coords": sample_c,  # (M, 3) int voxel grid coords
            "raw_coordinates": sample_f[:, :4],  # (M, 4) xyz + time
            "features": sample_f[:, 4:],  # (M, 2) intensity + distance
            "inverse_map": torch.from_numpy(inverse_map.astype(np.int64)),
            "n_points": n_cur,
            # per-point ground truth (original resolution, not voxelized), for
            # quality_metrics.py's mIoU/accuracy/PQ, not used by anomaly scoring.
            "gt_tag": df["object_tag"].to_numpy(np.int64),
            "gt_instance": df["object_id"].to_numpy(np.int64),
        }


def eval_collate(batch: list[dict]) -> dict:
    """One frame per batch: each frame has its own voxel grid, so we don't
    pad/stack multiple frames together."""
    assert len(batch) == 1, "lidar_panoptic processes one frame at a time"
    b = batch[0]
    d = b["data"]
    coords = d["coords"]
    batch_coords = torch.hstack([torch.zeros(len(coords), 1, dtype=coords.dtype), coords]).int()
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
    model.load_state_dict({k[len("model.") :]: v for k, v in ckpt["state_dict"].items() if k.startswith("model.")})
    return model


def _forward(model: Mask4Former, batch: dict, device: torch.device) -> tuple[dict, torch.Tensor]:
    """Runs the model once; returns its raw output dict and the inverse_map
    (voxel -> original point index) needed to project any per-voxel result
    back to per-point resolution."""
    batch_coords = batch["batch_coords"].to(device, non_blocking=True)
    raw_coordinates = batch["raw_coordinates"].to(device, non_blocking=True)
    features = batch["features"].to(device, non_blocking=True)
    inverse_map = batch["inverse_map"].to(device, non_blocking=True)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=_AMP["enabled"]):
        out = model(batch_coords, features, raw_coordinates, device, is_eval=True)
    return out, inverse_map


# bf16 autocast for the forward pass (``--amp``; the checkpoint was trained bf16-mixed)
_AMP = {"enabled": False}


def compute_scores_and_predictions(
    model: Mask4Former,
    batch: dict,
    device: torch.device,
    scores: tuple[str, ...] = ("confidence",),
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    """One forward pass -> per-point ``({score_name: anomaly_score},
    semantic_class_id, instance_id)``, all at original point resolution (see
    the module docstring for the score definitions).

    ``semantic_class_id`` is in [0, 26) (Mask4Former's class ids).
    ``instance_id`` is the winning query index + 1 (>=1, unique per frame);
    meaningless for "stuff" classes — see ``quality_metrics.STUFF_CLASS_IDS``.
    Both come from the panoptic (confidence) assignment, independent of the
    requested scores. Used by ``quality_metrics.py``'s mIoU/accuracy/PQ.
    """
    out, inverse_map = _forward(model, batch, device)

    probs = out["pred_logits"][0].float().softmax(-1)[:, :-1]  # (100, 26), drop no-object
    class_conf, classes = probs.max(dim=1)  # (100,) each
    fg_conf = out["pred_masks"][0].float().sigmoid()  # (num_voxels, 100)
    conf_per_voxel, ins_voxel = (class_conf[None, :] * fg_conf).max(dim=1)
    sem_voxel = classes[ins_voxel]

    voxel_scores: dict[str, torch.Tensor] = {}
    if "confidence" in scores:
        voxel_scores["confidence"] = -conf_per_voxel
    if "maxlogit" in scores or "rba" in scores:
        sem_map = fg_conf @ probs  # (num_voxels, 26), Mask2Former's semantic inference
        if "maxlogit" in scores:
            voxel_scores["maxlogit"] = -sem_map.amax(dim=1)
        if "rba" in scores:
            voxel_scores["rba"] = -sem_map.tanh().sum(dim=1)

    point_scores = {name: voxel_scores[name][inverse_map] for name in scores}  # (N,) each
    sem_pred = sem_voxel[inverse_map]  # (N,)
    ins_pred = (ins_voxel + 1)[inverse_map]  # (N,)
    return point_scores, sem_pred, ins_pred


def compute_point_scores(model: Mask4Former, batch: dict, device: torch.device) -> torch.Tensor:
    """Per-point negative panoptic confidence for one frame (see module
    docstring). Reused by ``multimodal/detectors.py`` for its point detector."""
    point_scores, _, _ = compute_scores_and_predictions(model, batch, device, ("confidence",))
    return point_scores["confidence"]


# --- sharding: per-shard evaluator state, merged later -----------------------


def _point_state(ev: PointEvaluator) -> dict:
    ev._drain()
    return {
        "by_type": ev._by_type,
        "by_scenario": ev._by_scenario,
        "n_clamped": ev._n_clamped,
        "n_total": ev._n_total,
    }


def _merge_point_states(states: list[dict]) -> PointEvaluator:
    ev = PointEvaluator()
    for st in states:
        for key, (pos, neg) in st["by_type"].items():
            ev._accumulate(ev._by_type, key, pos, neg, ev._n_bins)
        for key, (pos, neg) in st["by_scenario"].items():
            ev._accumulate(ev._by_scenario, key, pos, neg, ev._scenario_bins)
        ev._n_clamped += st["n_clamped"]
        ev._n_total += st["n_total"]
    return ev


def run_frames(model: Mask4Former, loader: DataLoader, device: torch.device, scores: tuple[str, ...]) -> dict:
    """Evaluation loop; returns a mergeable state dict (see ``_merge_states``)."""
    point_evals = {name: PointEvaluator(num_workers=8) for name in scores}
    semantic_eval = SemanticEvaluator()
    panoptic_eval = PanopticQualityEvaluator()
    frame_scores_gpu: dict[str, list[torch.Tensor]] = {name: [] for name in scores}
    frame_sids: list[str] = []
    frame_fids: list[int] = []

    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating", unit="frame", mininterval=30):
            point_scores, sem_pred, ins_pred = compute_scores_and_predictions(model, batch, device, scores)

            sid = batch["scenario_id"]
            fid = batch["timestep_id"]
            for name in scores:
                point_evals[name].update([point_scores[name]], [sid], [fid])
                frame_scores_gpu[name].append(point_scores[name].max())
            frame_sids.append(sid)
            frame_fids.append(fid)
            if len(frame_sids) % 500 == 0:
                # fold finished histograms in as we go: undrained futures hold
                # ~1 MB of counts each, and one big drain at the end is slow
                for ev in point_evals.values():
                    ev._drain()

            gt_class = raw_tag_to_class_id(batch["gt_tag"])
            valid = gt_class >= 0  # drops ignored classes (Unlabeled/Sky/Other)
            sem_pred_np = sem_pred.cpu().numpy()[valid]
            ins_pred_np = ins_pred.cpu().numpy()[valid]
            gt_class = gt_class[valid]
            gt_instance = batch["gt_instance"][valid]

            semantic_eval.update(sem_pred_np, gt_class)
            panoptic_eval.update(sem_pred_np, ins_pred_np, gt_class, gt_instance)

    return {
        "scores": list(scores),
        "point": {name: _point_state(ev) for name, ev in point_evals.items()},
        # one D2H per score for all frames
        "frame_scores": {name: (torch.stack(v).cpu().tolist() if v else []) for name, v in frame_scores_gpu.items()},
        "frame_sids": frame_sids,
        "frame_fids": frame_fids,
        "semantic_conf": semantic_eval._conf,
        "panoptic": {k: getattr(panoptic_eval, k) for k in ("tp", "fp", "fn", "iou_sum")},
    }


def finalize(states: list[dict], window: int, out_suffix: str) -> None:
    """Compute metrics from one or more shard states and write the outputs."""
    scores = states[0]["scores"]
    assert all(st["scores"] == scores for st in states), "shards were run with different --scores"

    semantic_eval = SemanticEvaluator()
    panoptic_eval = PanopticQualityEvaluator()
    for st in states:
        semantic_eval._conf += st["semantic_conf"]
        for k in ("tp", "fp", "fn", "iou_sum"):
            getattr(panoptic_eval, k).__iadd__(st["panoptic"][k])
    quality = {**semantic_eval.compute(), **panoptic_eval.compute()}

    sids = [s for st in states for s in st["frame_sids"]]
    fids = [f for st in states for f in st["frame_fids"]]
    if len(set(zip(sids, fids))) != len(sids):
        raise RuntimeError("duplicate (scenario, frame) pairs across shards")
    print(f"{len(sids)} frames from {len(states)} shard(s)", flush=True)

    for name in scores:
        frame_scores = [x for st in states for x in st["frame_scores"][name]]
        point_eval = _merge_point_states([st["point"][name] for st in states])
        sensor_eval = SensorEvaluator(sensor="lidar")
        timestep_eval = TimestepEvaluator()
        scenario_eval = ScenarioEvaluator()
        sensor_eval.update(frame_scores, sids, fids)
        timestep_eval.update(frame_scores, sids, fids)
        for sid, score in sensor_eval.max_per_scenario().items():
            scenario_eval.update(score, sid)

        results = {
            "point": point_eval.compute(),
            "sensor": sensor_eval.compute(),
            "timestep": timestep_eval.compute(),
            "scenario": scenario_eval.compute(),
            "quality": quality,
            "config": {"window": window, "score": name},
        }
        tag = f"_w{window}_{name}{out_suffix}"

        print("\n" + "=" * 60)
        print(f"Mask4Former ({name}, window {window}) Baseline Results")
        print("=" * 60)
        pprint.pprint({k: v for k, v in results.items() if k != "quality"}, width=80)

        out_path = _HERE / f"results{tag}.json"
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        sensor_eval.to_dataframe().to_feather(_HERE / f"scores_sensor{tag}.feather")
        timestep_eval.to_dataframe().to_feather(_HERE / f"scores_timestep{tag}.feather")
        scenario_eval.to_dataframe().to_feather(_HERE / f"scores_scenario{tag}.feather")
        print(f"\nResults saved to {out_path} (+ scores_*{tag}.feather)", flush=True)
    print("quality:", json.dumps({k: v for k, v in quality.items() if not k.startswith("per_class")}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--checkpoint", type=str, default=str(CHECKPOINT_DIR / "mask4former.pt"))
    parser.add_argument(
        "--data-root",
        type=str,
        default=str(DEFAULT_DATA_ROOT),
        help="dataset root (contains train/ and test/); created on download",
    )
    parser.add_argument("--download", action="store_true", help="download missing dataset parts into --data-root first")
    parser.add_argument("--window", type=int, default=2, choices=[1, 2], help="LiDAR sweeps per input (see docstring)")
    parser.add_argument(
        "--scores",
        type=str,
        default="maxlogit,confidence",
        help=f"comma-separated anomaly scores to evaluate, from {SCORES}",
    )
    parser.add_argument("--out-suffix", type=str, default="", help="appended to every output file name")
    parser.add_argument("--num-shards", type=int, default=1, help="split the test frames into N shards")
    parser.add_argument("--shard", type=int, default=0, help="which shard this process evaluates")
    parser.add_argument("--merge", action="store_true", help="combine all shard states into the final outputs")
    parser.add_argument(
        "--sample-stride",
        type=int,
        default=1,
        help="evaluate every Nth frame of the test index (for a quick preview "
        "run before committing to the full, slower evaluation)",
    )
    parser.add_argument("--amp", action="store_true", help="bf16 autocast for the forward pass")
    parser.add_argument(
        "--torch-threads",
        type=int,
        default=8,
        help="CPU intra-op threads of the main process (torch's default, one per core, "
        "oversubscribes the machine when several shards run side by side)",
    )
    args = parser.parse_args()
    _AMP["enabled"] = args.amp
    torch.set_num_threads(args.torch_threads)

    scores = tuple(s.strip() for s in args.scores.split(",") if s.strip())
    unknown = set(scores) - set(SCORES)
    if unknown:
        parser.error(f"unknown scores {sorted(unknown)}; choose from {SCORES}")
    shard_dir = _HERE / "shards" / f"w{args.window}{args.out_suffix}"

    if args.merge:
        paths = [shard_dir / f"shard_{i:03d}.pt" for i in range(args.num_shards)]
        missing = [str(p) for p in paths if not p.exists()]
        if missing:
            raise SystemExit(f"missing shard states: {missing}")
        finalize([torch.load(p, weights_only=False) for p in paths], args.window, args.out_suffix)
        return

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
    index = PointCloudDataset(root=args.data_root, split="test", clip_len=1, stride=1, download=args.download).index

    eval_ds = WithIdentifiers(EvalDataset(index, window=args.window))
    indices = list(range(0, len(eval_ds), args.sample_stride))
    # contiguous blocks, so each worker mostly stays within a scenario (pose cache)
    indices = [int(i) for i in np.array_split(np.asarray(indices), args.num_shards)[args.shard]]
    eval_ds = torch.utils.data.Subset(eval_ds, indices)
    print(
        f"Evaluating {len(eval_ds)} of {len(index)} frames (window {args.window}, scores {scores}, "
        f"stride {args.sample_stride}, shard {args.shard}/{args.num_shards})",
        flush=True,
    )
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

    state = run_frames(model, loader, device, scores)

    if args.num_shards == 1:
        finalize([state], args.window, args.out_suffix)
    else:
        shard_dir.mkdir(parents=True, exist_ok=True)
        out = shard_dir / f"shard_{args.shard:03d}.pt"
        tmp = out.with_suffix(".tmp")
        torch.save(state, tmp)
        tmp.rename(out)  # atomic: a present shard file is always complete
        print(f"Shard state saved to {out}", flush=True)


if __name__ == "__main__":
    main()
