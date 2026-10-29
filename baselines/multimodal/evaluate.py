"""Multi-modal max-fusion baseline on CarlAnomaly (timestep + scenario level).

Four per-frame detectors:

- **seg**  — Mask2Former **RbA** (``-Σ_k tanh f_k``, Nayal et al. ICCV'23), max
  over the frame's pixels; normalized into ``[0, 1]``. Replaces the original
  DeepLabV3 MaxLogit detector (see ``rgb_mask2former/``); test-set scores are
  read from that baseline's cached ``scores_sensor_*.feather`` rather than
  re-run here (see the module-level note below).
- **ffp**  — future-frame-prediction squared error (``frame_prediction/``, a
  U-Net predicting the next frame from ``context_frames`` prior ones), max
  over the frame's pixels; normalized into ``[0, 1]``. Replaces the original
  LiDAR/Mask4Former panoptic-confidence ("point") detector — a temporal
  detector in place of a second spatial one, so this baseline's two learned
  channels are no longer redundant with each other in what they can catch
  (see ``vjepa_prediction/`` and ``rgb_mask2former/``'s READMEs for why
  spatial and temporal detectors are complementary on this benchmark).
  FFP cannot score a scenario's leading ``context_frames`` timesteps (no
  context yet); those frames get a normalized ffp score of ``0.0`` ("no
  signal") in the fused score.
- **collision** — ``1.0`` if any collision that frame, else ``0.0``.
- **weather** — monitors the logged weather vector (simulator metadata) and
  scores how far it has moved since the scenario's first timestep: the norm
  of the per-column change in units of that column's std over the train
  split (``--weather-detector change``, the default). The weather never
  changes within a normal scenario, so the score is exactly ``0.0`` on normal
  data and grows with the size of a change; it enters the fusion unclipped.
  ``--weather-detector residual`` restores the earlier detector (thresholded
  residual of the weather-prediction model, see below), which reacted to how
  hard a weather condition is to estimate from the image rather than to a
  change of the weather.

seg/ffp are learned and uncalibrated, living on very different scales, so
before fusion each is min-max normalized into ``[0, 1]`` using percentile
bounds (``p1``/``p99``) measured on the **held-out validation split the models
were trained against** (the same ``--val-fraction``/seed used by train.py,
normal-only) — scenarios those networks never saw, and never the test set.
weather and collision are both binary "did an event happen" detectors: a first
version of this baseline fed the weather model's *continuous* normalized
residual straight into the max-fusion (like seg/ffp), but that measurably
hurt results — ``max()`` is an OR over the four detectors, and OR-ing four
noisy continuous signals compounds their false-positive rate on normal
scenarios far more than it helps the true positives, since any one of them
spiking is enough to inflate a normal scenario's fused score. The old GT-based
oracle rule avoided this by construction (it was exactly ``0.0`` on essentially
every normal frame, contributing no noise). weather now gets the same shape
back deliberately: its own "usual variation" — the ``--weather-ood-pct``
percentile (default p99) of the model's residual on the held-out validation
(normal) frames — is used as a threshold, and the detector fires
``--weather-active-score`` only when a frame's residual exceeds it, ``0.0``
otherwise. This trades a bit of weather's own standalone ranking resolution
for not contaminating the fused score on normal data. The active score is
``2.0`` rather than ``1.0`` so a genuine weather firing strictly outranks
seg/ffp frames that merely happen to saturate their own ``[0, 1]``
percentile ceiling — under plain ``max()`` those would otherwise tie with a
real weather event at the ``1.0`` ceiling, which AUROC only credits as a
half-win.

The timestep-level (per-frame) multi-modal score is the ``max`` over the four
detectors.

The scenario-level score does **not** simply take the max-per-scenario of that
per-frame fusion: doing so lets the noisy, uncalibrated learned detectors
saturate normal scenarios to ``1.0`` over ~300 frames, which swamps the
reliable binary detectors. Instead each modality is first reduced to one score
per scenario with a reducer matched to its temporal profile — a robust high
**quantile** for the dense/noisy learned detectors (seg/ffp,
``--scenario-quantile``), and ``max`` for the sparse single-frame binary
detectors (collision/weather, where a real anomaly may last a single frame) —
and only then fused with ``max``. Each component detector is also evaluated
individually for comparison.

**Test-set scoring is read from cache, not re-run.** ``seg``'s canonical
frame set (188,100 front-camera test frames) is identical to
``rgb_mask2former/evaluate.py``'s own test run, and ``ffp``'s to
``frame_prediction/evaluate.py``'s (a strict subset — FFP's leading-context
frames per scenario are simply absent). Re-running either model over the
whole test set here would be pure duplicated compute, so this script instead
reads their already-saved ``scores_sensor*.feather``. ``weather``/``collision``
test scores are unaffected by this swap (same weather model as before) and
are likewise read from this baseline's own previously-saved
``raw_scores_test.feather`` rather than re-run, with a scenario-coverage
assertion guarding against a stale/mismatched cache.

**Validation-set scoring (for seg/ffp normalization bounds) cannot be read
from cache** — neither ``rgb_mask2former`` nor ``frame_prediction`` has ever
been evaluated on this baseline's held-out validation split (5% of *train*
scenarios, a different split from the test set both were evaluated against),
so this script still runs fresh (but cheap — ~5% of train, further
subsampled by ``--val-stride``) inference for those two detectors only.
weather's validation scores are unaffected by the swap and are read from
cache the same way as the test set, with the same coverage assertion.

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
import pandas as pd
import torch

from carlanomaly.index import ScenarioIndex
from carlanomaly.evaluator import TimestepEvaluator, ScenarioEvaluator
from baselines.multimodal.detectors import (
    FrameKey,
    run_mask2former_frame_scores,
    run_ffp_frame_scores,
    collision_frame_scores,
    run_weather_frame_scores,
    weather_change_frame_scores,
    weather_change_scale,
)

DEFAULT_DATA_ROOT = Path("./data")
_HERE = Path(__file__).resolve().parent
MASK2FORMER_CKPT = _HERE.parent / "rgb_mask2former" / "checkpoints" / "mask2former_swin_l_full.pt"
FFP_CKPT = _HERE.parent / "frame_prediction" / "checkpoints" / "unet_ffp.pt"
WEATHER_CKPT = _HERE.parent / "weather_prediction" / "checkpoints" / "weather_resnet18.pt"
MASK2FORMER_TEST_SCORES = _HERE.parent / "rgb_mask2former" / "scores_sensor_swinl_full_rba.feather"
FFP_TEST_SCORES = _HERE.parent / "frame_prediction" / "scores_sensor.feather"
OUT_DIR = _HERE

DETECTORS = ["seg", "ffp", "collision", "weather", "fused"]


def _build_val_index(data_root: str, val_fraction: float, seed: int, stride: int,
                     download: bool, clip_len: int = 1) -> ScenarioIndex:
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
    index = ScenarioIndex(data_root, split="train", clip_len=clip_len, stride=stride,
                          download=download, parts=["base"])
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


def _load_frame_score_feather(path: Path, score_col: str = "score") -> Dict[FrameKey, float]:
    df = pd.read_feather(path)
    return {(sid, int(fid)): float(s) for sid, fid, s in
            zip(df["scenario_id"], df["timestep_id"], df[score_col])}


def _cached_val_component(cache_path: Path, column: str, expected_scenarios: set[str]) -> Dict[FrameKey, float] | None:
    """Reuse a previously-saved validation-split column (weather is unaffected
    by the seg/ffp swap) IF its scenario set matches the current val split
    exactly. Returns ``None`` (triggering a fresh run) on any mismatch or
    missing file, rather than silently trusting a possibly-stale cache."""
    if not cache_path.exists():
        return None
    df = pd.read_feather(cache_path)
    if column not in df.columns:
        return None
    if set(df["scenario_id"].unique()) != expected_scenarios:
        return None
    return {(sid, int(fid)): float(v) for sid, fid, v in
            zip(df["scenario_id"], df["timestep_id"], df[column])}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seg-batch-size", type=int, default=8)
    parser.add_argument("--ffp-batch-size", type=int, default=16)
    parser.add_argument("--weather-batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--mask2former-score", type=str, default="rba", choices=["rba", "maxlogit"],
                        help="scoring rule for the seg detector's validation-split pass; "
                             "the test-set seg scores are read from whichever cached feather "
                             "--mask2former-test-scores points at, independent of this flag")
    parser.add_argument("--mask2former-checkpoint", type=str, default=str(MASK2FORMER_CKPT))
    parser.add_argument("--mask2former-test-scores", type=str, default=str(MASK2FORMER_TEST_SCORES))
    parser.add_argument("--ffp-checkpoint", type=str, default=str(FFP_CKPT))
    parser.add_argument("--ffp-test-scores", type=str, default=str(FFP_TEST_SCORES))
    parser.add_argument(
        "--scenario-quantile", type=float, default=0.95,
        help="per-scenario quantile for the learned (seg/ffp/weather) detectors "
             "before fusion; the binary detector (collision) always uses max.",
    )
    parser.add_argument(
        "--val-fraction", type=float, default=0.05,
        help="held-out fraction of train scenarios used for normalization; must "
             "match the training-time --val-fraction so the same scenarios are used.",
    )
    parser.add_argument("--val-stride", type=int, default=10)
    parser.add_argument(
        "--reuse-val-cache", action="store_true",
        help="reuse the seg/ffp validation scores saved by a previous run "
             "(raw_scores_val*.feather) when they cover exactly the current validation "
             "frames, instead of re-scoring them; only valid if neither checkpoint, "
             "--mask2former-score nor the validation split changed since.",
    )
    parser.add_argument(
        "--val-seed", type=int, default=42,
        help="must match the training-time split seed so the held-out scenarios "
             "are exactly those the models did not train on.",
    )
    parser.add_argument("--norm-lo-pct", type=float, default=1.0)
    parser.add_argument("--norm-hi-pct", type=float, default=99.0)
    parser.add_argument(
        "--weather-detector", choices=["change", "residual"], default="change",
        help="change: soft score of how far the logged weather moved since the scenario "
             "start (calibrated on train); residual: the earlier thresholded residual of "
             "the weather-prediction model.",
    )
    parser.add_argument(
        "--weather-ood-pct", type=float, default=99.0,
        help="percentile of the weather model's per-frame residual on the held-out "
             "validation (normal) frames, used as the 'usual variation' threshold; "
             "a test frame's residual exceeding it fires the weather detector.",
    )
    parser.add_argument(
        "--weather-active-score", type=float, default=2.0,
        help="fused score contributed when weather fires (else 0.0). >1.0 strictly "
             "outranks seg/ffp frames that merely saturate their own [0,1] percentile "
             "ceiling, instead of tying with them at 1.0 under max()-fusion.",
    )
    parser.add_argument("--data-root", type=str, default=str(DEFAULT_DATA_ROOT),
                        help="dataset root (contains train/ and test/); created on download")
    parser.add_argument("--download", action="store_true",
                        help="download missing dataset parts into --data-root first")
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    mask2former_ckpt_path = Path(args.mask2former_checkpoint)
    ffp_ckpt_path = Path(args.ffp_checkpoint)
    mask2former_scores_path = Path(args.mask2former_test_scores)
    ffp_scores_path = Path(args.ffp_test_scores)
    for p, what in [(mask2former_ckpt_path, "Mask2Former checkpoint"),
                    (ffp_ckpt_path, "FFP checkpoint"),
                    *([(WEATHER_CKPT, "weather_prediction checkpoint")]
                      if args.weather_detector == "residual" else []),
                    (mask2former_scores_path, "rgb_mask2former cached test scores"),
                    (ffp_scores_path, "frame_prediction cached test scores")]:
        if not p.exists():
            raise SystemExit(
                f"{what} not found: {p}\n"
                f"The multimodal baseline reuses rgb_mask2former's, frame_prediction's, "
                f"and weather_prediction's checkpoints/cached scores; train/evaluate "
                f"those baselines first, or point the relevant --* flag elsewhere."
            )
    mask2former_ckpt = torch.load(mask2former_ckpt_path, map_location="cpu", weights_only=False)
    ffp_ckpt = torch.load(ffp_ckpt_path, map_location="cpu", weights_only=False)
    weather_ckpt = (torch.load(WEATHER_CKPT, map_location="cpu", weights_only=False)
                    if args.weather_detector == "residual" else None)
    context_frames = ffp_ckpt["context_frames"]

    # --- Validation-set normalization bounds for the two learned detectors ---
    # (Fresh inference: neither model has ever been scored on this split before.)
    print("Building held-out validation split (train, normal-only) for normalization …", flush=True)
    val_index = _build_val_index(args.data_root, args.val_fraction, args.val_seed,
                                 args.val_stride, args.download, clip_len=1)
    ffp_val_index = _build_val_index(args.data_root, args.val_fraction, args.val_seed,
                                     args.val_stride, args.download, clip_len=context_frames + 1)
    val_scenarios = {str(r.path) for r in val_index.records}
    print(f"  val scenarios: {len(val_index.records)} (held out from training), "
          f"frames: {len(val_index)} (seg) / {len(ffp_val_index)} (ffp)", flush=True)

    val_seg = val_ffp = None
    if args.reuse_val_cache:
        val_seg = _cached_val_component(OUT_DIR / "raw_scores_val.feather", "seg", val_scenarios)
        val_ffp = _cached_val_component(OUT_DIR / "raw_scores_val_ffp.feather", "ffp", val_scenarios)
        if val_seg is not None and len(val_seg) != len(val_index):
            val_seg = None
        if val_ffp is not None and len(val_ffp) != len(ffp_val_index):
            val_ffp = None
    if val_seg is None:
        print("Scoring validation frames (seg = Mask2Former RbA) …", flush=True)
        val_seg = run_mask2former_frame_scores(
            val_index, mask2former_ckpt, device, args.seg_batch_size, args.num_workers,
            score=args.mask2former_score, desc="val-seg",
        )
    else:
        print(f"  reused cached seg scores for {len(val_seg)} validation frames", flush=True)
    if val_ffp is None:
        print("Scoring validation frames (ffp) …", flush=True)
        val_ffp = run_ffp_frame_scores(
            ffp_val_index, ffp_ckpt, device, args.ffp_batch_size, args.num_workers, desc="val-ffp",
        )
    else:
        print(f"  reused cached ffp scores for {len(val_ffp)} validation frames", flush=True)

    print("Loading validation frames (weather, unaffected by the seg/ffp swap) …", flush=True)
    val_weather = (_cached_val_component(OUT_DIR / "raw_scores_val.feather", "weather", val_scenarios)
                   if args.weather_detector == "residual" else {})
    if val_weather is None:
        print("  no matching cached weather validation scores found; running fresh …", flush=True)
        val_weather = run_weather_frame_scores(
            val_index, weather_ckpt, device, args.weather_batch_size, args.num_workers,
            data_root=args.data_root, desc="val-weather",
        )
    elif val_weather:
        print(f"  reused cached weather scores for {len(val_weather)} validation frames", flush=True)

    seg_keys = list(val_seg.keys())
    pd.DataFrame({
        "scenario_id": [k[0] for k in seg_keys],
        "timestep_id": [k[1] for k in seg_keys],
        "seg": [val_seg[k] for k in seg_keys],
        "weather": [val_weather.get(k, float("nan")) for k in seg_keys],
    }).to_feather(OUT_DIR / "raw_scores_val.feather")
    ffp_keys = list(val_ffp.keys())
    pd.DataFrame({
        "scenario_id": [k[0] for k in ffp_keys],
        "timestep_id": [k[1] for k in ffp_keys],
        "ffp": [val_ffp[k] for k in ffp_keys],
    }).to_feather(OUT_DIR / "raw_scores_val_ffp.feather")
    print(f"Raw validation detector scores saved to {OUT_DIR}", flush=True)

    seg_lo, seg_hi = _norm_bounds(val_seg, args.norm_lo_pct, args.norm_hi_pct)
    ffp_lo, ffp_hi = _norm_bounds(val_ffp, args.norm_lo_pct, args.norm_hi_pct)
    weather_threshold = float(np.percentile(
        np.fromiter(val_weather.values(), dtype=np.float64), args.weather_ood_pct,
    )) if val_weather else float("nan")
    print(f"  seg     norm bounds: lo={seg_lo:.4f} hi={seg_hi:.4f}", flush=True)
    print(f"  ffp     norm bounds: lo={ffp_lo:.4f} hi={ffp_hi:.4f}", flush=True)
    print(f"  weather OOD threshold (p{args.weather_ood_pct:g} of val residual): "
          f"{weather_threshold:.4f}", flush=True)

    # --- Test scores: read from cache instead of re-running any model -------
    print("Loading test frames (seg) from rgb_mask2former's cached scores …", flush=True)
    seg_test = _load_frame_score_feather(mask2former_scores_path)
    print(f"  {len(seg_test)} frames (this is the canonical test frame set)", flush=True)

    print("Loading test frames (ffp) from frame_prediction's cached scores …", flush=True)
    ffp_test = _load_frame_score_feather(ffp_scores_path)
    print(f"  {len(ffp_test)} frames "
          f"({len(seg_test) - len(ffp_test)} of seg's frames unscored by ffp: "
          f"each scenario's leading {context_frames} frames)", flush=True)

    keys = list(seg_test.keys())
    sids = [k[0] for k in keys]
    fids = [k[1] for k in keys]
    test_scenarios = {s for s, _ in keys}

    # Read weather/collision from this baseline's own previously-saved cache
    # *before* it gets overwritten below with the new (seg, ffp) columns.
    print("Loading test frames (weather, collision) from this baseline's own cache …", flush=True)
    raw_test_cache = OUT_DIR / "raw_scores_test.feather"
    weather_test = (_cached_val_component(raw_test_cache, "weather", test_scenarios)
                    if args.weather_detector == "residual" else None)
    collision_test = None
    if raw_test_cache.exists():
        _df = pd.read_feather(raw_test_cache)
        if "collision" in _df.columns and set(_df["scenario_id"].unique()) == test_scenarios:
            collision_test = {(sid, int(fid)): float(v) for sid, fid, v in
                              zip(_df["scenario_id"], _df["timestep_id"], _df["collision"])}

    test_index = None
    if weather_test is None or collision_test is None:
        print("  no matching cached weather/collision test scores found; building test index …",
              flush=True)
        test_index = ScenarioIndex(args.data_root, split="test", clip_len=1, stride=1,
                                   download=args.download, parts=["base"])
        if weather_test is None and args.weather_detector == "change":
            print("Calibrating the weather-change detector on the train split …", flush=True)
            train_index = ScenarioIndex(args.data_root, split="train", clip_len=1, stride=1,
                                        download=args.download, parts=["base"])
            weather_scale = weather_change_scale(train_index)
            train_change = weather_change_frame_scores(train_index, weather_scale)
            weather_train_max = max(train_change.values())
            print(f"  columns: {list(weather_scale.index)}", flush=True)
            print(f"  largest score on train (normal) frames: {weather_train_max:.4f}", flush=True)
            weather_test = weather_change_frame_scores(test_index, weather_scale)
        elif weather_test is None:
            print("Scoring test frames (weather) …", flush=True)
            weather_test = run_weather_frame_scores(
                test_index, weather_ckpt, device, args.weather_batch_size, args.num_workers,
                data_root=args.data_root, desc="test-weather",
            )
        if collision_test is None:
            print("Computing collision scores …", flush=True)
            collision_test = collision_frame_scores(test_index)
    else:
        print(f"  reused cached weather/collision scores for {len(keys)} test frames", flush=True)

    # Raw (pre-normalization/pre-threshold) per-detector test scores, cached so
    # future fusion-formula experiments (thresholds, active-score values,
    # reducers, norm bounds) can be recomputed without re-running any model.
    # ffp raw score is NaN (not 0.0) for seg's canonical frames ffp couldn't
    # score, distinguishing "no data" from "the model output 0.0".
    pd.DataFrame({
        "scenario_id": sids,
        "timestep_id": fids,
        "seg": [seg_test[k] for k in keys],
        "ffp": [ffp_test.get(k, float("nan")) for k in keys],
        "weather": [weather_test[k] for k in keys],
        "collision": [collision_test[k] for k in keys],
    }).to_feather(OUT_DIR / "raw_scores_test.feather")
    print(f"Raw test detector scores saved to {OUT_DIR / 'raw_scores_test.feather'}", flush=True)

    seg_n: Dict[FrameKey, float] = {}
    ffp_n: Dict[FrameKey, float] = {}
    weather_n: Dict[FrameKey, float] = {}
    fused: Dict[FrameKey, float] = {}
    for k in keys:
        sn = _normalize(seg_test[k], seg_lo, seg_hi)
        # Frames ffp couldn't score (leading context_frames of each scenario)
        # get normalized score 0.0 -- "no signal" -- rather than normalizing a
        # placeholder raw value, since ffp's raw scale has no natural zero.
        fn = _normalize(ffp_test[k], ffp_lo, ffp_hi) if k in ffp_test else 0.0
        if args.weather_detector == "change":
            wn = weather_test[k]
        else:
            wn = args.weather_active_score if weather_test[k] > weather_threshold else 0.0
        c = collision_test[k]
        seg_n[k] = sn
        ffp_n[k] = fn
        weather_n[k] = wn
        fused[k] = max(sn, fn, c, wn)

    print(f"Fused {len(keys)} frames "
          f"(collision-active: {int(sum(collision_test[k] for k in keys))}, "
          f"weather-active: {sum(1 for k in keys if weather_n[k] > 0)})", flush=True)

    # --- Per-frame (timestep) scores: max-fusion is fine frame-by-frame ---
    component_scores = {
        "seg": seg_n,
        "ffp": ffp_n,
        "collision": collision_test,
        "weather": weather_n,
        "fused": fused,
    }

    # --- Scenario aggregation: reduce each modality per scenario, then fuse ---
    # Learned continuous detectors use a robust high quantile; the binary
    # event detectors (collision/weather) use max — a single anomalous frame
    # should flag the whole scenario.
    def quantile(a: np.ndarray) -> float:
        return float(np.quantile(a, args.scenario_quantile))

    def maximum(a: np.ndarray) -> float:
        return float(np.max(a))

    scen_seg = _scenario_scores(seg_n, sids, fids, quantile)
    scen_ffp = _scenario_scores(ffp_n, sids, fids, quantile)
    scen_weather = _scenario_scores(weather_n, sids, fids, maximum)
    scen_coll = _scenario_scores(collision_test, sids, fids, maximum)
    scen_fused = {
        sid: max(scen_seg[sid], scen_ffp[sid], scen_coll[sid], scen_weather[sid])
        for sid in scen_seg
    }
    scenario_scores = {
        "seg": scen_seg,
        "ffp": scen_ffp,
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
        "seg_model": "rgb_mask2former (Mask2Former Swin-L, full-set) + " + args.mask2former_score,
        "ffp_model": "frame_prediction (U-Net FFP)",
        "seg_norm": [seg_lo, seg_hi],
        "ffp_norm": [ffp_lo, ffp_hi],
        "ffp_context_frames": context_frames,
        "ffp_unscored_frames": len(seg_test) - len(ffp_test),
        "weather_detector": args.weather_detector,
        **({"weather_columns": list(weather_scale.index),
            "weather_scale": weather_scale.round(6).to_dict(),
            "weather_train_max": weather_train_max}
           if args.weather_detector == "change" else
           {"weather_ood_pct": args.weather_ood_pct,
            "weather_threshold": weather_threshold,
            "weather_active_score": args.weather_active_score}),
        "weather_active_frames": int(sum(1 for k in keys if weather_n[k] > 0)),
        "val_fraction": args.val_fraction,
        "val_seed": args.val_seed,
        "val_scenarios": len(val_index.records),
        "val_frames": len(val_index),
        "scenario_quantile": args.scenario_quantile,
        "scenario_agg": "quantile(seg,ffp) + max(collision,weather), fused by max",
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
