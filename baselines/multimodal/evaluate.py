"""Multi-modal max-fusion baseline on CarlAnomaly (timestep + scenario level).

Four per-frame detectors, each producing a score in ``[0, 1]``:

- **seg**     — DeepLabV3 MaxLogit (``-max logit``), max over the frame's pixels.
- **point**   — Mask4Former negative panoptic confidence, max over the frame's
  points (see ``baselines/lidar_panoptic/evaluate.py``).
- **collision** — ``1.0`` if any collision that frame, else ``0.0``.
- **weather** — normalized squared residual between the weather-prediction
  model's from-image weather estimate and the true weather vector (see
  ``baselines/weather_prediction/evaluate.py``); a real, non-oracle detector
  that infers a weather shift from pixels rather than reading the ground-truth
  weather delta directly.

Three of the four detectors are learned and uncalibrated, living on very
different scales, so before fusion each is min-max normalized into ``[0, 1]``
using percentile bounds (``p1``/``p99``) measured on the **held-out validation
split the seg/point models were trained against** (the same
``--val-fraction``/seed used by train.py, normal-only) — scenarios those
networks never saw, and never the test set.  The weather model has no
equivalent train/val split of its own (it's trained on the same held-out
fraction of the "train" scenarios, see ``weather_prediction/train.py``), so
its bounds are measured on that same validation index for consistency.
Calibrating on training-seen scenarios would bias the bounds low. Collision is
the only detector that's already binary.

The timestep-level (per-frame) multi-modal score is the ``max`` over the four
normalized detectors.

The scenario-level score does **not** simply take the max-per-scenario of that
per-frame fusion: doing so lets the noisy, uncalibrated learned detectors
saturate normal scenarios to ``1.0`` over ~300 frames, which swamps the
reliable binary detector. Instead each modality is first reduced to one score
per scenario with a reducer matched to its temporal profile — a robust high
**quantile** for the dense/noisy learned detectors (seg/point/weather,
``--scenario-quantile``), and ``max`` for the sparse single-frame binary
detector (collision, where a real anomaly may last a single frame) — and only
then fused with ``max``. Each component detector is also evaluated
individually for comparison.

The validation and test seg/point/weather scores are all computed here from
the same ``detectors.py`` pipeline (using the rgb_segmentation, lidar_panoptic
Mask4Former, and weather_prediction checkpoints), so all sides are guaranteed
to be on the same scale — a prerequisite for the normalization to be valid.

Usage:
    python baselines/multimodal/evaluate.py [--gpu 0]
"""

from __future__ import annotations

import argparse
import json
import pprint
import random
from collections import defaultdict
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
import torch

from carlanomaly.index import ScenarioIndex
from carlanomaly.datasets.pointcloud import PointCloudDataset
from carlanomaly.evaluator import TimestepEvaluator, ScenarioEvaluator
from baselines.multimodal.detectors import (
    FrameKey,
    run_seg_frame_scores,
    run_point_frame_scores,
    collision_frame_scores,
    run_weather_frame_scores,
)

DEFAULT_DATA_ROOT = Path("./data")
_HERE = Path(__file__).resolve().parent
SEG_CKPT = _HERE.parent / "rgb_segmentation" / "checkpoints" / "deeplabv3_r50_msp.pt"
MASK4FORMER_CKPT = _HERE.parent / "lidar_panoptic" / "checkpoints" / "mask4former_carla.ckpt"
WEATHER_CKPT = _HERE.parent / "weather_prediction" / "checkpoints" / "weather_resnet18.pt"
OUT_DIR = _HERE

DETECTORS = ["seg", "point", "collision", "weather", "fused"]


def _build_val_index(data_root: str, val_fraction: float, seed: int, stride: int,
                     download: bool) -> ScenarioIndex:
    """Reconstruct the model's *actual* held-out validation split.

    The seg/point checkpoints were trained with ``_split_by_scenario(index,
    val_fraction, seed)`` (train.py), which holds out ``val_fraction`` of the
    train scenarios. We replicate that exact selection here so the normalization
    bounds are measured on normal scenarios the models **never trained on** —
    otherwise (e.g. a random subset of all of train) the calibration leaks
    training scenarios, the models are overconfident on them, and the resulting
    bounds are biased low.

    Scenario membership depends only on the record count and ``seed`` (not on
    ``clip_len``/``stride``), so it matches training regardless of the ``stride``
    we use here to frame-subsample for scoring cost.

    This is the one place in the baselines that constructs ``ScenarioIndex``
    directly rather than going through a per-modality dataset: the devkit
    exposes no public API for building an index over an arbitrary scenario
    subset (no ``.subset()``/``from_records()``), so filtering ``_records``
    and rebuilding ``_index`` is the only way to do this today."""
    index = ScenarioIndex(data_root, split="train", clip_len=1, stride=stride,
                          download=download, parts=["base", "lidar"])
    recs = list(index.records)
    n_val = max(1, int(len(recs) * val_fraction))
    val_rec_idxs = sorted(random.Random(seed).sample(range(len(recs)), n_val))
    index._records = [recs[i] for i in val_rec_idxs]
    index._index = index._build_index()
    return index


def _norm_bounds(scores: Dict[FrameKey, float], lo_pct: float, hi_pct: float) -> Tuple[float, float]:
    vals = np.fromiter(scores.values(), dtype=np.float64)
    return float(np.percentile(vals, lo_pct)), float(np.percentile(vals, hi_pct))


def _normalize(x: float, lo: float, hi: float) -> float:
    if hi <= lo:
        return 0.0
    return float(min(1.0, max(0.0, (x - lo) / (hi - lo))))


Reducer = Callable[[np.ndarray], float]


def _scenario_scores(
    frame_scores: Dict[FrameKey, float],
    sids: List[str],
    fids: List[int],
    reduce: Reducer,
) -> Dict[str, float]:
    """Reduce a detector's per-frame scores to one score per scenario.

    ``reduce`` is chosen per modality: a robust high quantile for the noisy
    learned detectors (so a few saturated frames don't pin the scenario at the
    clip ceiling), ``max`` for the sparse binary detectors (so a single-frame
    event still counts)."""
    by_scen: Dict[str, List[float]] = defaultdict(list)
    for s, f in zip(sids, fids):
        by_scen[s].append(frame_scores[(s, int(f))])
    return {sid: float(reduce(np.asarray(v, dtype=np.float64))) for sid, v in by_scen.items()}


def _eval_detector(
    frame_scores: Dict[FrameKey, float],
    sids: List[str],
    fids: List[int],
    scenario_scores: Dict[str, float],
) -> Dict:
    """Timestep metrics from per-frame scores + scenario metrics from the
    pre-aggregated per-scenario scores."""
    scores = [frame_scores[(s, f)] for s, f in zip(sids, fids)]
    timestep = TimestepEvaluator()
    timestep.update(scores, sids, fids)
    scenario = ScenarioEvaluator()
    for sid, score in scenario_scores.items():
        scenario.update(score, sid)
    return {"timestep": timestep, "scenario": scenario}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seg-batch-size", type=int, default=16)
    parser.add_argument("--weather-batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument(
        "--scenario-quantile", type=float, default=0.95,
        help="per-scenario quantile for the learned (seg/point/weather) detectors "
             "before fusion; the binary detector (collision) always uses max.",
    )
    parser.add_argument(
        "--val-fraction", type=float, default=0.05,
        help="held-out fraction of train scenarios used for normalization; must "
             "match the training-time --val-fraction so the same scenarios are used.",
    )
    parser.add_argument("--val-stride", type=int, default=10)
    parser.add_argument(
        "--val-seed", type=int, default=42,
        help="must match the training-time split seed so the held-out scenarios "
             "are exactly those the models did not train on.",
    )
    parser.add_argument("--norm-lo-pct", type=float, default=1.0)
    parser.add_argument("--norm-hi-pct", type=float, default=99.0)
    parser.add_argument("--data-root", type=str, default=str(DEFAULT_DATA_ROOT),
                        help="dataset root (contains train/ and test/); created on download")
    parser.add_argument("--no-download", dest="download", action="store_false",
                        help="do not auto-download missing dataset parts")
    parser.set_defaults(download=True)
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    for ckpt_path in (SEG_CKPT, MASK4FORMER_CKPT, WEATHER_CKPT):
        if not ckpt_path.exists():
            raise SystemExit(
                f"Checkpoint not found: {ckpt_path}\n"
                f"The multimodal baseline reuses the rgb_segmentation checkpoint, "
                f"the lidar_panoptic Mask4Former checkpoint, and the "
                f"weather_prediction checkpoint. Download them with "
                f"./download_checkpoints.sh, or train/fetch them via their "
                f"respective baseline directories."
            )
    seg_ckpt = torch.load(SEG_CKPT, map_location="cpu", weights_only=False)
    point_ckpt = torch.load(MASK4FORMER_CKPT, map_location="cpu", weights_only=False)
    weather_ckpt = torch.load(WEATHER_CKPT, map_location="cpu", weights_only=False)

    # --- Validation-set normalization bounds for the two learned detectors ---
    print("Building held-out validation split (train, normal-only) for normalization …", flush=True)
    val_index = _build_val_index(args.data_root, args.val_fraction, args.val_seed,
                                 args.val_stride, args.download)
    print(f"  val scenarios: {len(val_index.records)} (held out from training), "
          f"frames: {len(val_index)}", flush=True)

    print("Scoring validation frames (seg) …", flush=True)
    val_seg = run_seg_frame_scores(
        val_index, seg_ckpt, device, args.seg_batch_size, args.num_workers, desc="val-seg",
    )
    print("Scoring validation frames (point) …", flush=True)
    val_point = run_point_frame_scores(
        val_index, point_ckpt, device, num_workers=args.num_workers, desc="val-point",
    )
    print("Scoring validation frames (weather) …", flush=True)
    val_weather = run_weather_frame_scores(
        val_index, weather_ckpt, device, args.weather_batch_size, args.num_workers,
        data_root=args.data_root, desc="val-weather",
    )

    seg_lo, seg_hi = _norm_bounds(val_seg, args.norm_lo_pct, args.norm_hi_pct)
    point_lo, point_hi = _norm_bounds(val_point, args.norm_lo_pct, args.norm_hi_pct)
    weather_lo, weather_hi = _norm_bounds(val_weather, args.norm_lo_pct, args.norm_hi_pct)
    print(f"  seg     norm bounds: lo={seg_lo:.4f} hi={seg_hi:.4f}", flush=True)
    print(f"  point   norm bounds: lo={point_lo:.4f} hi={point_hi:.4f}", flush=True)
    print(f"  weather norm bounds: lo={weather_lo:.4f} hi={weather_hi:.4f}", flush=True)

    # --- Test scores: computed with the same pipeline as validation ---
    print("Building test index …", flush=True)
    test_index = PointCloudDataset(root=args.data_root, split="test", clip_len=1, stride=1,
                                   download=args.download).index
    print(f"  test frames: {len(test_index)}", flush=True)

    print("Scoring test frames (seg) …", flush=True)
    seg_test = run_seg_frame_scores(
        test_index, seg_ckpt, device, args.seg_batch_size, args.num_workers, desc="test-seg",
    )
    print("Scoring test frames (point) …", flush=True)
    point_test = run_point_frame_scores(
        test_index, point_ckpt, device, num_workers=args.num_workers, desc="test-point",
    )
    print("Scoring test frames (weather) …", flush=True)
    weather_test = run_weather_frame_scores(
        test_index, weather_ckpt, device, args.weather_batch_size, args.num_workers,
        data_root=args.data_root, desc="test-weather",
    )

    print("Computing collision scores …", flush=True)
    collision_test = collision_frame_scores(test_index)

    # Canonical frame set = the seg feather (same frames the other baselines used).
    keys = list(seg_test.keys())
    sids = [k[0] for k in keys]
    fids = [k[1] for k in keys]

    seg_n: Dict[FrameKey, float] = {}
    point_n: Dict[FrameKey, float] = {}
    weather_n: Dict[FrameKey, float] = {}
    fused: Dict[FrameKey, float] = {}
    for k in keys:
        sn = _normalize(seg_test[k], seg_lo, seg_hi)
        pn = _normalize(point_test[k], point_lo, point_hi)
        wn = _normalize(weather_test[k], weather_lo, weather_hi)
        c = collision_test[k]
        seg_n[k] = sn
        point_n[k] = pn
        weather_n[k] = wn
        fused[k] = max(sn, pn, c, wn)

    print(f"Fused {len(keys)} frames "
          f"(collision-active: {int(sum(collision_test[k] for k in keys))})", flush=True)

    # --- Per-frame (timestep) scores: max-fusion is fine frame-by-frame ---
    component_scores = {
        "seg": seg_n,
        "point": point_n,
        "collision": collision_test,
        "weather": weather_n,
        "fused": fused,
    }

    # --- Scenario aggregation: reduce each modality per scenario, then fuse ---
    # Learned detectors use a robust high quantile; the binary detector uses max.
    def quantile(a: np.ndarray) -> float:
        return float(np.quantile(a, args.scenario_quantile))

    def maximum(a: np.ndarray) -> float:
        return float(np.max(a))

    scen_seg = _scenario_scores(seg_n, sids, fids, quantile)
    scen_point = _scenario_scores(point_n, sids, fids, quantile)
    scen_weather = _scenario_scores(weather_n, sids, fids, quantile)
    scen_coll = _scenario_scores(collision_test, sids, fids, maximum)
    scen_fused = {
        sid: max(scen_seg[sid], scen_point[sid], scen_coll[sid], scen_weather[sid])
        for sid in scen_seg
    }
    scenario_scores = {
        "seg": scen_seg,
        "point": scen_point,
        "collision": scen_coll,
        "weather": scen_weather,
        "fused": scen_fused,
    }

    # --- Evaluate each detector + the fused score ---
    evals = {
        name: _eval_detector(component_scores[name], sids, fids, scenario_scores[name])
        for name in DETECTORS
    }

    results = {
        name: {
            "timestep": ev["timestep"].compute(),
            "scenario": ev["scenario"].compute(),
        }
        for name, ev in evals.items()
    }
    results["_config"] = {
        "seg_norm": [seg_lo, seg_hi],
        "point_norm": [point_lo, point_hi],
        "weather_norm": [weather_lo, weather_hi],
        "val_fraction": args.val_fraction,
        "val_seed": args.val_seed,
        "val_scenarios": len(val_index.records),
        "val_frames": len(val_index),
        "scenario_quantile": args.scenario_quantile,
        "scenario_agg": "quantile(seg,point,weather) + max(collision), fused by max",
    }

    print("\n" + "=" * 64)
    print("Multi-modal Max-Fusion Baseline Results")
    print("=" * 64)
    print(f"{'detector':<12} {'timestep AUROC':>14} {'scenario AUROC':>16}")
    print("-" * 44)
    for name in DETECTORS:
        o = results[name]["timestep"]["auroc"]
        s = results[name]["scenario"]["auroc"]
        print(f"{name:<12} {o:>14.4f} {s:>16.4f}")
    print("=" * 64)
    pprint.pprint(results, width=100)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {OUT_DIR / 'results.json'}", flush=True)

    evals["fused"]["timestep"].to_dataframe().to_feather(OUT_DIR / "scores_timestep.feather")
    evals["fused"]["scenario"].to_dataframe().to_feather(OUT_DIR / "scores_scenario.feather")
    print(f"Fused score DataFrames saved to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
