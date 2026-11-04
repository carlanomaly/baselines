"""Multi-modal max-fusion baseline on CarlAnomaly (timestep + scenario level).

Four per-frame detectors:

- **seg**  — Mask2Former **RbA** (``-Σ_k tanh f_k``, Nayal et al. ICCV'23), max
  over the frame's pixels; normalized into ``[0, 1]``. Replaces the original
  DeepLabV3 MaxLogit detector (see ``rgb_mask2former/``); test-set scores are
  read from that baseline's cached ``scores_sensor_*.feather`` rather than
  re-run here (see the module-level note below).
- **temporal** — a learned temporal detector, normalized into ``[0, 1]``:
  by default **V-JEPA 2** latent prediction error (``vjepa_prediction/``,
  fine-tuned predictor, mean over tokens; ``--temporal-detector vjepa``), or
  the earlier future-frame-prediction error (``frame_prediction/``,
  ``--temporal-detector ffp``). A temporal detector next to the spatial one,
  so the two learned channels are not redundant in what they can catch (see
  ``vjepa_prediction/`` and ``rgb_mask2former/``'s READMEs). Neither can score
  a scenario's leading frames (no context yet); those get a normalized score
  of ``0.0`` ("no signal") in the fused score.
- **collision** — ``--collision-active-score`` (``2.0``) if any collision that
  frame, else ``0.0``.
- **weather** — by default (``--weather-detector predicted``) built on the
  weather-prediction model (``weather_prediction/``, a ResNet-18 that estimates
  the weather vector from the front image alone): the change of its smoothed
  estimate over the last ``--weather-lag`` frames (means over
  ``--weather-window`` frames each). A weather change in CarlAnomaly ramps
  over ~50 frames, far below the frame-to-frame jitter of the estimate, hence
  the comparison across a gap instead of between consecutive frames. It fires
  above its largest value on the held-out validation scenarios and then
  contributes ``--weather-active-score`` times its ratio to that threshold
  (``0.0`` below). ``--weather-detector change`` instead reads the *logged*
  weather (simulator metadata, exactly ``0.0`` on normal scenarios), and
  ``residual`` thresholds the weather model's residual against the logged
  weather, which reacts to how hard a weather condition is to estimate rather
  than to a change of the weather.

seg/temporal are learned and uncalibrated, living on very different scales, so
before fusion each is min-max normalized into ``[0, 1]`` using percentile
bounds (``p1``/``p99``) measured on the **held-out validation split the models
were trained against** (the same ``--val-fraction``/seed used by train.py,
normal-only) — scenarios those networks never saw, and never the test set.
weather and collision are "did an event happen" detectors and are exactly
``0.0`` unless they fire: ``max()`` is an OR over the four detectors, and
OR-ing several noisy continuous signals compounds their false-positive rate on
normal scenarios far more than it helps the true positives (a first version
that fed the weather model's continuous residual straight into the fusion
measurably hurt). A firing event detector scores at least ``2.0``
(``--weather-active-score``, ``--collision-active-score``) so it strictly
outranks seg/temporal frames that merely saturate their own ``[0, 1]``
percentile ceiling; at ``1.0`` a collision would only tie with them.

The timestep-level (per-frame) multi-modal score is the ``max`` over the four
detectors.

The scenario-level score does **not** simply take the max-per-scenario of that
per-frame fusion: doing so lets the noisy learned detectors saturate normal
scenarios to ``1.0`` over ~300 frames, which swamps the event detectors.
Instead each modality is first reduced to one score per scenario — a robust
high **quantile** for the learned detectors (``--scenario-quantile``), ``max``
for collision/weather (a real event may last a single frame) — and only then
fused with ``max``. Each component detector is also evaluated individually.

**Test-set scores of seg and temporal are read from cache, not re-run**: their
baselines' own ``scores_sensor*.feather`` cover the same front-camera test
frames. Collision (and the residual weather detector) are read from this
baseline's previous ``raw_scores_test.feather``; weather predictions from
``weather_pred_test.feather`` with ``--reuse-val-cache``. Every cache is checked
to cover exactly the expected scenarios, and cached scenario paths are
re-rooted onto ``--data-root``, so caches made on another machine can be used.

**Validation-set scores (for the normalization bounds and the weather
threshold) are computed here** — none of the source baselines was ever scored
on this held-out split (5% of *train* scenarios); ``--reuse-val-cache`` reuses
them from a previous run of this script.

Usage:
    python baselines/multimodal/evaluate.py [--gpu 0]
"""

from __future__ import annotations

import argparse
import json
import pprint
import random
import re
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from carlanomaly.evaluator import ScenarioEvaluator, TimestepEvaluator
from carlanomaly.index import ScenarioIndex

from baselines.multimodal.detectors import (
    FrameKey,
    collision_frame_scores,
    run_ffp_frame_scores,
    run_mask2former_frame_scores,
    run_vjepa_frame_scores,
    run_weather_frame_scores,
    run_weather_predictions,
    weather_change_frame_scores,
    weather_change_scale,
    weather_predicted_change_scores,
)

DEFAULT_DATA_ROOT = Path("./data")
_HERE = Path(__file__).resolve().parent
MASK2FORMER_CKPT = _HERE.parent / "rgb_mask2former" / "checkpoints" / "mask2former_swin_l_full.pt"
FFP_CKPT = _HERE.parent / "frame_prediction" / "checkpoints" / "unet_ffp.pt"
WEATHER_CKPT = _HERE.parent / "weather_prediction" / "checkpoints" / "weather_resnet18.pt"
MASK2FORMER_TEST_SCORES = _HERE.parent / "rgb_mask2former" / "scores_sensor_swinl_full_rba.feather"
FFP_TEST_SCORES = _HERE.parent / "frame_prediction" / "scores_sensor.feather"
VJEPA_CKPT = _HERE.parent / "vjepa_prediction" / "checkpoints" / "vjepa2_predictor.pt"
VJEPA_TEST_SCORES = _HERE.parent / "vjepa_prediction" / "scores_sensor_indomain_mean.feather"
OUT_DIR = _HERE


def _build_val_index(
    data_root: str, val_fraction: float, seed: int, stride: int, download: bool, clip_len: int = 1
) -> ScenarioIndex:
    """Reconstruct the model's *actual* held-out validation split.

    The seg/ffp checkpoints were trained with ``_split_by_scenario(index,
    val_fraction, seed)`` (train.py), which holds out ``val_fraction`` of the
    train scenarios. We replicate that exact selection here so the normalization
    bounds are measured on normal scenarios the models **never trained on** —
    otherwise (e.g. a random subset of all of train) the calibration leaks
    training scenarios, the models are overconfident on them, and the resulting
    bounds are biased low.

    Scenario membership depends only on the record count and ``seed`` (not on
    ``clip_len``/``stride``), so it matches training regardless of ``clip_len``/
    ``stride`` we use here to window/subsample for scoring cost. ``clip_len``
    must be 1 for the single-frame detectors (seg) but ``context_frames + 1``
    for FFP, which needs rolling (context, target) clips — pass the value the
    caller's detector needs.
    """
    index = ScenarioIndex(data_root, split="train", clip_len=clip_len, stride=stride, download=download, parts=["base"])
    recs = list(index.records)
    n_val = max(1, int(len(recs) * val_fraction))
    val_rec_idxs = sorted(random.Random(seed).sample(range(len(recs)), n_val))
    index._records = [recs[i] for i in val_rec_idxs]
    index._index = index._build_index()
    return index


def _norm_bounds(scores: dict[FrameKey, float], lo_pct: float, hi_pct: float) -> tuple[float, float]:
    vals = np.fromiter(scores.values(), dtype=np.float64)
    return float(np.percentile(vals, lo_pct)), float(np.percentile(vals, hi_pct))


def _normalize(x: float, lo: float, hi: float) -> float:
    if hi <= lo:
        return 0.0
    return float(min(1.0, max(0.0, (x - lo) / (hi - lo))))


Reducer = Callable[[np.ndarray], float]


def _scenario_scores(
    frame_scores: dict[FrameKey, float],
    sids: list[str],
    fids: list[int],
    reduce: Reducer,
) -> dict[str, float]:
    """Reduce a detector's per-frame scores to one score per scenario.

    ``reduce`` is chosen per modality: a robust high quantile for the noisy
    learned detectors (so a few saturated frames don't pin the scenario at the
    clip ceiling), ``max`` for the sparse binary detectors (so a single-frame
    event still counts)."""
    by_scen: dict[str, list[float]] = defaultdict(list)
    for s, f in zip(sids, fids):
        by_scen[s].append(frame_scores[(s, int(f))])
    return {sid: float(reduce(np.asarray(v, dtype=np.float64))) for sid, v in by_scen.items()}


def _eval_detector(
    frame_scores: dict[FrameKey, float],
    sids: list[str],
    fids: list[int],
    scenario_scores: dict[str, float],
) -> dict:
    """Timestep metrics from per-frame scores + scenario metrics from the
    pre-aggregated per-scenario scores."""
    scores = [frame_scores[(s, f)] for s, f in zip(sids, fids)]
    timestep = TimestepEvaluator()
    timestep.update(scores, sids, fids)
    scenario = ScenarioEvaluator()
    for sid, score in scenario_scores.items():
        scenario.update(score, sid)
    return {"timestep": timestep, "scenario": scenario}


_SPLIT_PATH = re.compile(r"(?:^|/)((?:train|test)/.+)$")


def _rebase(scenario_id: str, data_root: str) -> str:
    """Re-root a cached scenario path onto ``data_root``, so caches written on
    another machine (or with another --data-root) match this run's scenario ids.
    Leaves the id unchanged when written with the same root."""
    m = _SPLIT_PATH.search(scenario_id)
    return str(Path(data_root) / m.group(1)) if m else scenario_id


def _load_frame_score_feather(path: Path, data_root: str, score_col: str = "score") -> dict[FrameKey, float]:
    df = pd.read_feather(path)
    return {
        (_rebase(sid, data_root), int(fid)): float(s)
        for sid, fid, s in zip(df["scenario_id"], df["timestep_id"], df[score_col])
    }


def _cached_frame_table(cache_path: Path, expected_scenarios: set[str], data_root: str) -> pd.DataFrame | None:
    """A cached per-frame table (e.g. weather predictions) with re-rooted scenario
    ids, or ``None`` if missing or not covering exactly ``expected_scenarios``."""
    if not cache_path.exists():
        return None
    df = pd.read_feather(cache_path)
    df["scenario_id"] = [_rebase(s, data_root) for s in df["scenario_id"]]
    return df if set(df["scenario_id"].unique()) == expected_scenarios else None


def _cached_val_component(
    cache_path: Path, column: str, expected_scenarios: set[str], data_root: str
) -> dict[FrameKey, float] | None:
    """Reuse a previously-saved validation-split column (weather is unaffected
    by the seg/temporal swap) IF its scenario set matches the current val split
    exactly. Returns ``None`` (triggering a fresh run) on any mismatch or
    missing file, rather than silently trusting a possibly-stale cache."""
    if not cache_path.exists():
        return None
    df = pd.read_feather(cache_path)
    if column not in df.columns:
        return None
    df["scenario_id"] = [_rebase(s, data_root) for s in df["scenario_id"]]
    df = df[df[column].notna()]
    if set(df["scenario_id"].unique()) != expected_scenarios:
        return None
    return {(sid, int(fid)): float(v) for sid, fid, v in zip(df["scenario_id"], df["timestep_id"], df[column])}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seg-batch-size", type=int, default=8)
    parser.add_argument("--ffp-batch-size", type=int, default=16)
    parser.add_argument("--vjepa-batch-size", type=int, default=1, help="clips per batch")
    parser.add_argument("--weather-batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument(
        "--mask2former-score",
        type=str,
        default="rba",
        choices=["rba", "maxlogit"],
        help="scoring rule for the seg detector's validation-split pass; "
        "the test-set seg scores are read from whichever cached feather "
        "--mask2former-test-scores points at, independent of this flag",
    )
    parser.add_argument("--mask2former-checkpoint", type=str, default=str(MASK2FORMER_CKPT))
    parser.add_argument("--mask2former-test-scores", type=str, default=str(MASK2FORMER_TEST_SCORES))
    parser.add_argument(
        "--temporal-detector",
        choices=["vjepa", "ffp"],
        default="vjepa",
        help="learned temporal detector fused with seg: V-JEPA 2 latent prediction error "
        "(default) or the earlier future-frame-prediction error.",
    )
    parser.add_argument("--ffp-checkpoint", type=str, default=str(FFP_CKPT))
    parser.add_argument("--ffp-test-scores", type=str, default=str(FFP_TEST_SCORES))
    parser.add_argument("--vjepa-checkpoint", type=str, default=str(VJEPA_CKPT))
    parser.add_argument("--vjepa-test-scores", type=str, default=str(VJEPA_TEST_SCORES))
    parser.add_argument(
        "--vjepa-clip-len", type=int, default=64, help="must match the run that produced --vjepa-test-scores"
    )
    parser.add_argument("--vjepa-clip-stride", type=int, default=32)
    parser.add_argument("--vjepa-context-slices", type=int, default=8)
    parser.add_argument("--vjepa-reduction", type=str, default="mean", choices=["mean", "max"])
    parser.add_argument(
        "--scenario-quantile",
        type=float,
        default=0.95,
        help="per-scenario quantile for the learned (seg/temporal) detectors "
        "before fusion; collision and weather always use max.",
    )
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.05,
        help="held-out fraction of train scenarios used for normalization; must "
        "match the training-time --val-fraction so the same scenarios are used.",
    )
    parser.add_argument("--val-stride", type=int, default=10)
    parser.add_argument(
        "--reuse-val-cache",
        action="store_true",
        help="reuse the validation scores and weather predictions saved by a previous run "
        "(raw_scores_val*.feather, weather_pred_*.feather) when they cover exactly the "
        "current scenarios, instead of re-scoring them; only valid if no checkpoint, "
        "--mask2former-score nor the validation split changed since.",
    )
    parser.add_argument(
        "--val-seed",
        type=int,
        default=42,
        help="must match the training-time split seed so the held-out scenarios "
        "are exactly those the models did not train on.",
    )
    parser.add_argument("--norm-lo-pct", type=float, default=1.0)
    parser.add_argument("--norm-hi-pct", type=float, default=99.0)
    parser.add_argument(
        "--weather-detector",
        choices=["predicted", "change", "residual"],
        default="predicted",
        help="predicted: change of the weather model's from-image estimate over the last "
        "--weather-lag frames, fired above its largest value on the validation split; "
        "change: distance of the *logged* weather from its value at the scenario start "
        "(simulator metadata); residual: thresholded residual of the weather model.",
    )
    parser.add_argument(
        "--weather-window", type=int, default=10, help="predicted: frames averaged on each side of the comparison"
    )
    parser.add_argument(
        "--weather-lag",
        type=int,
        default=50,
        help="predicted: frames between the two compared windows (weather changes in CarlAnomaly ramp over ~50 frames)",
    )
    parser.add_argument(
        "--weather-segment-len",
        type=int,
        default=300,
        help="predicted: validation scenarios are cut into pieces of this "
        "length (the test scenario length) before taking the maximum",
    )
    parser.add_argument(
        "--weather-ood-pct",
        type=float,
        default=99.0,
        help="residual: percentile of the weather model's per-frame residual on the held-out "
        "validation (normal) frames used as the firing threshold.",
    )
    parser.add_argument(
        "--weather-active-score",
        type=float,
        default=2.0,
        help="fused score of a firing weather detector (residual: constant; predicted: at the "
        "threshold, growing proportionally above it). >1.0 strictly outranks seg/temporal "
        "frames that merely saturate their own [0,1] percentile ceiling.",
    )
    parser.add_argument(
        "--collision-active-score",
        type=float,
        default=2.0,
        help="fused score of a frame with a collision (else 0.0); >1.0 for the same reason as --weather-active-score.",
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default=str(DEFAULT_DATA_ROOT),
        help="dataset root (contains train/ and test/); created on download",
    )
    parser.add_argument("--download", action="store_true", help="download missing dataset parts into --data-root first")
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    root = args.data_root
    temporal = args.temporal_detector
    weather_model_needed = args.weather_detector in ("predicted", "residual")

    mask2former_ckpt_path = Path(args.mask2former_checkpoint)
    temporal_ckpt_path = Path(args.vjepa_checkpoint if temporal == "vjepa" else args.ffp_checkpoint)
    seg_scores_path = Path(args.mask2former_test_scores)
    temporal_scores_path = Path(args.vjepa_test_scores if temporal == "vjepa" else args.ffp_test_scores)
    for p, what in [
        (mask2former_ckpt_path, "Mask2Former checkpoint"),
        (temporal_ckpt_path, f"{temporal} checkpoint"),
        *([(WEATHER_CKPT, "weather_prediction checkpoint")] if weather_model_needed else []),
        (seg_scores_path, "rgb_mask2former cached test scores"),
        (temporal_scores_path, f"{temporal} cached test scores"),
    ]:
        if not p.exists():
            raise SystemExit(
                f"{what} not found: {p}\n"
                f"The multimodal baseline reuses the checkpoints and cached test scores of "
                f"rgb_mask2former, {'vjepa_prediction' if temporal == 'vjepa' else 'frame_prediction'} "
                f"and weather_prediction; train/evaluate those baselines first, or point the "
                f"relevant --* flag elsewhere."
            )
    mask2former_ckpt = torch.load(mask2former_ckpt_path, map_location="cpu", weights_only=False)
    temporal_ckpt = torch.load(temporal_ckpt_path, map_location="cpu", weights_only=False)
    weather_ckpt = torch.load(WEATHER_CKPT, map_location="cpu", weights_only=False) if weather_model_needed else None
    context_frames = temporal_ckpt["context_frames"] if temporal == "ffp" else None

    # --- Validation-set normalization bounds for the two learned detectors ---
    print("Building held-out validation split (train, normal-only) for normalization …", flush=True)
    val_index = _build_val_index(root, args.val_fraction, args.val_seed, args.val_stride, args.download, clip_len=1)
    if temporal == "ffp":
        temporal_val_index = _build_val_index(
            root, args.val_fraction, args.val_seed, args.val_stride, args.download, clip_len=context_frames + 1
        )
    else:
        temporal_val_index = _build_val_index(
            root, args.val_fraction, args.val_seed, args.vjepa_clip_stride, args.download, clip_len=args.vjepa_clip_len
        )
    val_scenarios = {str(r.path) for r in val_index.records}
    print(
        f"  val scenarios: {len(val_index.records)} (held out from training), "
        f"frames: {len(val_index)} (seg) / {len(temporal_val_index)} ({temporal} "
        f"{'frames' if temporal == 'ffp' else 'clips'})",
        flush=True,
    )

    temporal_val_cache = OUT_DIR / f"raw_scores_val_{temporal}.feather"
    val_seg = val_temporal = None
    if args.reuse_val_cache:
        val_seg = _cached_val_component(OUT_DIR / "raw_scores_val.feather", "seg", val_scenarios, root)
        val_temporal = _cached_val_component(temporal_val_cache, temporal, val_scenarios, root)
        if val_seg is not None and len(val_seg) != len(val_index):
            val_seg = None
        if temporal == "ffp" and val_temporal is not None and len(val_temporal) != len(temporal_val_index):
            val_temporal = None
    if val_seg is None:
        print("Scoring validation frames (seg = Mask2Former RbA) …", flush=True)
        val_seg = run_mask2former_frame_scores(
            val_index,
            mask2former_ckpt,
            device,
            args.seg_batch_size,
            args.num_workers,
            score=args.mask2former_score,
            desc="val-seg",
        )
    else:
        print(f"  reused cached seg scores for {len(val_seg)} validation frames", flush=True)
    if val_temporal is None:
        print(f"Scoring validation frames ({temporal}) …", flush=True)
        if temporal == "ffp":
            val_temporal = run_ffp_frame_scores(
                temporal_val_index,
                temporal_ckpt,
                device,
                args.ffp_batch_size,
                args.num_workers,
                desc="val-ffp",
            )
        else:
            val_temporal = run_vjepa_frame_scores(
                temporal_val_index,
                temporal_ckpt,
                device,
                args.vjepa_context_slices,
                args.vjepa_reduction,
                args.vjepa_batch_size,
                args.num_workers,
                desc="val-vjepa",
            )
    else:
        print(f"  reused cached {temporal} scores for {len(val_temporal)} validation frames", flush=True)

    print(f"Validation frames (weather, {args.weather_detector}) …", flush=True)
    val_weather: dict[FrameKey, float] = {}
    if args.weather_detector == "residual":
        val_weather = _cached_val_component(OUT_DIR / "raw_scores_val.feather", "weather", val_scenarios, root)
        if val_weather is None:
            val_weather = run_weather_frame_scores(
                val_index,
                weather_ckpt,
                device,
                args.weather_batch_size,
                args.num_workers,
                data_root=root,
                desc="val-weather",
            )
    elif args.weather_detector == "predicted":
        pred_cache = OUT_DIR / "weather_pred_val.feather"
        val_pred = _cached_frame_table(pred_cache, val_scenarios, root) if args.reuse_val_cache else None
        if val_pred is None:
            # every frame of the val scenarios: the score compares frames ``--weather-lag`` apart
            full_val_index = _build_val_index(root, args.val_fraction, args.val_seed, 1, args.download, clip_len=1)
            val_pred = run_weather_predictions(
                full_val_index,
                weather_ckpt,
                device,
                args.weather_batch_size,
                args.num_workers,
                data_root=root,
                desc="val-weather",
            )
            val_pred.to_feather(pred_cache)
        else:
            print(f"  reused cached weather predictions for {len(val_pred)} validation frames", flush=True)
        val_weather = weather_predicted_change_scores(
            val_pred, args.weather_window, args.weather_lag, args.weather_segment_len
        )

    seg_keys = list(val_seg.keys())
    pd.DataFrame(
        {
            "scenario_id": [k[0] for k in seg_keys],
            "timestep_id": [k[1] for k in seg_keys],
            "seg": [val_seg[k] for k in seg_keys],
            "weather": [val_weather.get(k, float("nan")) for k in seg_keys],
        }
    ).to_feather(OUT_DIR / "raw_scores_val.feather")
    t_keys = list(val_temporal.keys())
    pd.DataFrame(
        {
            "scenario_id": [k[0] for k in t_keys],
            "timestep_id": [k[1] for k in t_keys],
            temporal: [val_temporal[k] for k in t_keys],
        }
    ).to_feather(temporal_val_cache)
    print(f"Raw validation detector scores saved to {OUT_DIR}", flush=True)

    seg_lo, seg_hi = _norm_bounds(val_seg, args.norm_lo_pct, args.norm_hi_pct)
    t_lo, t_hi = _norm_bounds(val_temporal, args.norm_lo_pct, args.norm_hi_pct)
    val_weather_values = np.fromiter(val_weather.values(), dtype=np.float64)
    weather_threshold = float("nan")
    if args.weather_detector == "residual":
        weather_threshold = float(np.percentile(val_weather_values, args.weather_ood_pct))
    elif args.weather_detector == "predicted":
        weather_threshold = float(val_weather_values.max())
    print(f"  seg      norm bounds: lo={seg_lo:.4f} hi={seg_hi:.4f}", flush=True)
    print(f"  {temporal:<8} norm bounds: lo={t_lo:.4f} hi={t_hi:.4f}", flush=True)
    print(f"  weather threshold: {weather_threshold:.4f}", flush=True)

    # --- Test scores: read from cache instead of re-running any model -------
    print("Loading test frames (seg) from rgb_mask2former's cached scores …", flush=True)
    seg_test = _load_frame_score_feather(seg_scores_path, root)
    print(f"  {len(seg_test)} frames (this is the canonical test frame set)", flush=True)
    print(f"Loading test frames ({temporal}) from its baseline's cached scores …", flush=True)
    temporal_test = _load_frame_score_feather(temporal_scores_path, root)
    print(
        f"  {len(temporal_test)} frames ({len(seg_test) - len(temporal_test)} of seg's frames "
        f"unscored: no temporal context yet)",
        flush=True,
    )

    keys = list(seg_test.keys())
    sids = [k[0] for k in keys]
    fids = [k[1] for k in keys]
    test_scenarios = {s for s, _ in keys}

    # Read weather/collision from this baseline's own previously-saved cache
    # *before* it gets overwritten below.
    raw_test_cache = OUT_DIR / "raw_scores_test.feather"
    weather_test = (
        _cached_val_component(raw_test_cache, "weather", test_scenarios, root)
        if args.weather_detector == "residual"
        else None
    )
    collision_test = _cached_val_component(raw_test_cache, "collision", test_scenarios, root)

    test_index = None

    def get_test_index() -> ScenarioIndex:
        nonlocal test_index
        if test_index is None:
            test_index = ScenarioIndex(root, split="test", clip_len=1, stride=1, download=args.download, parts=["base"])
        return test_index

    weather_scale = None
    weather_train_max = float("nan")
    if args.weather_detector == "predicted":
        pred_cache = OUT_DIR / "weather_pred_test.feather"
        test_pred = _cached_frame_table(pred_cache, test_scenarios, root) if args.reuse_val_cache else None
        if test_pred is None:
            print("Predicting the weather of every test frame …", flush=True)
            test_pred = run_weather_predictions(
                get_test_index(),
                weather_ckpt,
                device,
                args.weather_batch_size,
                args.num_workers,
                data_root=root,
                desc="test-weather",
            )
            test_pred.to_feather(pred_cache)
        else:
            print(f"  reused cached weather predictions for {len(test_pred)} test frames", flush=True)
        weather_test = weather_predicted_change_scores(test_pred, args.weather_window, args.weather_lag)
    elif args.weather_detector == "change":
        print("Calibrating the weather-change detector on the train split …", flush=True)
        train_index = ScenarioIndex(root, split="train", clip_len=1, stride=1, download=args.download, parts=["base"])
        weather_scale = weather_change_scale(train_index)
        weather_train_max = max(weather_change_frame_scores(train_index, weather_scale).values())
        weather_test = weather_change_frame_scores(get_test_index(), weather_scale)
    elif weather_test is None:
        print("Scoring test frames (weather residual) …", flush=True)
        weather_test = run_weather_frame_scores(
            get_test_index(),
            weather_ckpt,
            device,
            args.weather_batch_size,
            args.num_workers,
            data_root=root,
            desc="test-weather",
        )
    if collision_test is None:
        print("Computing collision scores …", flush=True)
        collision_test = collision_frame_scores(get_test_index())

    # Raw (pre-normalization/pre-threshold) per-detector test scores, cached so
    # future fusion-formula experiments can be recomputed without re-running any
    # model. The temporal raw score is NaN (not 0.0) for frames it couldn't score.
    pd.DataFrame(
        {
            "scenario_id": sids,
            "timestep_id": fids,
            "seg": [seg_test[k] for k in keys],
            temporal: [temporal_test.get(k, float("nan")) for k in keys],
            "weather": [weather_test[k] for k in keys],
            "collision": [collision_test[k] for k in keys],
        }
    ).to_feather(raw_test_cache)
    print(f"Raw test detector scores saved to {raw_test_cache}", flush=True)

    seg_n: dict[FrameKey, float] = {}
    temporal_n: dict[FrameKey, float] = {}
    weather_n: dict[FrameKey, float] = {}
    collision_n: dict[FrameKey, float] = {}
    fused: dict[FrameKey, float] = {}
    for k in keys:
        sn = _normalize(seg_test[k], seg_lo, seg_hi)
        # Frames the temporal detector couldn't score (no context yet) get 0.0
        # -- "no signal" -- since its raw scale has no natural zero.
        tn = _normalize(temporal_test[k], t_lo, t_hi) if k in temporal_test else 0.0
        w = weather_test[k]
        if args.weather_detector == "change":
            wn = w
        elif args.weather_detector == "predicted":
            wn = args.weather_active_score * w / weather_threshold if w > weather_threshold else 0.0
        else:
            wn = args.weather_active_score if w > weather_threshold else 0.0
        c = args.collision_active_score * collision_test[k]
        seg_n[k] = sn
        collision_n[k] = c
        temporal_n[k] = tn
        weather_n[k] = wn
        fused[k] = max(sn, tn, c, wn)

    print(
        f"Fused {len(keys)} frames "
        f"(collision-active: {int(sum(collision_test[k] for k in keys))}, "
        f"weather-active: {sum(1 for k in keys if weather_n[k] > 0)})",
        flush=True,
    )

    detectors = ["seg", temporal, "collision", "weather", "fused"]
    component_scores = {
        "seg": seg_n,
        temporal: temporal_n,
        "collision": collision_n,
        "weather": weather_n,
        "fused": fused,
    }

    # --- Scenario aggregation: reduce each modality per scenario, then fuse ---
    # Learned continuous detectors use a robust high quantile; the event
    # detectors (collision/weather) use max — a single anomalous frame
    # should flag the whole scenario.
    def quantile(a: np.ndarray) -> float:
        return float(np.quantile(a, args.scenario_quantile))

    def maximum(a: np.ndarray) -> float:
        return float(np.max(a))

    scen_seg = _scenario_scores(seg_n, sids, fids, quantile)
    scen_temporal = _scenario_scores(temporal_n, sids, fids, quantile)
    scen_weather = _scenario_scores(weather_n, sids, fids, maximum)
    scen_coll = _scenario_scores(collision_n, sids, fids, maximum)
    scen_fused = {sid: max(scen_seg[sid], scen_temporal[sid], scen_coll[sid], scen_weather[sid]) for sid in scen_seg}
    scenario_scores = {
        "seg": scen_seg,
        temporal: scen_temporal,
        "collision": scen_coll,
        "weather": scen_weather,
        "fused": scen_fused,
    }

    # --- Evaluate each detector + the fused score ---
    evals = {name: _eval_detector(component_scores[name], sids, fids, scenario_scores[name]) for name in detectors}

    results = {
        name: {
            "timestep": ev["timestep"].compute(),
            "scenario": ev["scenario"].compute(),
        }
        for name, ev in evals.items()
    }
    weather_config = {
        "predicted": {
            "weather_window": args.weather_window,
            "weather_lag": args.weather_lag,
            "weather_segment_len": args.weather_segment_len,
            "weather_threshold": weather_threshold,
            "weather_active_score": args.weather_active_score,
        },
        "change": {
            "weather_columns": list(weather_scale.index) if weather_scale is not None else None,
            "weather_scale": weather_scale.round(6).to_dict() if weather_scale is not None else None,
            "weather_train_max": weather_train_max,
        },
        "residual": {
            "weather_ood_pct": args.weather_ood_pct,
            "weather_threshold": weather_threshold,
            "weather_active_score": args.weather_active_score,
        },
    }[args.weather_detector]
    results["_config"] = {
        "seg_model": "rgb_mask2former (Mask2Former Swin-L, full-set) + " + args.mask2former_score,
        "temporal_detector": temporal,
        "temporal_model": (
            f"vjepa_prediction (V-JEPA 2, fine-tuned predictor, {args.vjepa_reduction} over tokens)"
            if temporal == "vjepa"
            else "frame_prediction (U-Net FFP)"
        ),
        "temporal_test_scores": str(temporal_scores_path),
        "seg_norm": [seg_lo, seg_hi],
        "temporal_norm": [t_lo, t_hi],
        "temporal_unscored_frames": len(seg_test) - len(temporal_test),
        "weather_detector": args.weather_detector,
        **weather_config,
        "weather_active_frames": int(sum(1 for k in keys if weather_n[k] > 0)),
        "collision_active_score": args.collision_active_score,
        "val_fraction": args.val_fraction,
        "val_seed": args.val_seed,
        "val_scenarios": len(val_index.records),
        "val_frames": len(val_index),
        "scenario_quantile": args.scenario_quantile,
        "scenario_agg": f"quantile(seg,{temporal}) + max(collision,weather), fused by max",
    }

    print("\n" + "=" * 64)
    print("Multi-modal Max-Fusion Baseline Results")
    print("=" * 64)
    print(f"{'detector':<12} {'timestep AUROC':>14} {'scenario AUROC':>16}")
    print("-" * 44)
    for name in detectors:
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
