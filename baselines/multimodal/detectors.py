"""Per-frame anomaly detectors for the multi-modal max-fusion baseline.

Each public function returns a ``dict[(scenario_id, frame_id) -> float]`` of
per-frame anomaly scores:

- :func:`run_seg_frame_scores` / :func:`run_point_frame_scores` — learned MaxLogit-
  style detectors (reduced by ``max`` over the frame). Used to score an
  arbitrary index (e.g. the validation subset for normalization).
- :func:`collision_frame_scores` — ``1.0`` if any collision that frame.
- :func:`weather_change_frame_scores` — how far the logged weather vector has
  moved since the scenario's first timestep, in units of its per-column std on
  the train split (the multimodal baseline's weather detector).
- :func:`run_weather_predictions` / :func:`weather_predicted_change_scores` —
  the weather-prediction model's from-image weather estimate, and how much
  that estimate has changed over the last frames (the default weather
  detector; uses the image only).
- :func:`run_vjepa_frame_scores` — V-JEPA 2 latent prediction error (for the
  validation split; test scores are read from ``vjepa_prediction``'s cache).
- :func:`run_weather_frame_scores` — normalized squared residual between the
  weather-prediction model's from-image weather estimate and the true weather
  vector (see ``baselines/weather_prediction/evaluate.py``); a real, non-oracle
  detector, unlike a rule that reads the ground-truth weather delta directly.

``scenario_id`` is ``str(record.path)`` to match the keys used by the saved
sensor/observation score feathers of the other baselines.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from carlanomaly.datasets import WithIdentifiers, carlanomaly_collate_fn
from carlanomaly.datasets.rgb import RGBDataset
from carlanomaly.datasets.weather import WeatherDataset
from carlanomaly.index import ScenarioIndex
from torch.utils.data import DataLoader, Dataset
from torchvision.models.segmentation import deeplabv3_resnet50
from torchvision.transforms.functional import normalize as _imagenet_normalize
from tqdm import tqdm

from baselines.frame_prediction.model import UNetFFP
from baselines.lidar_panoptic.evaluate import (
    EvalDataset as _PanopticEvalDataset,
    build_model as _build_panoptic_model,
    compute_point_scores,
    eval_collate as _panoptic_eval_collate,
)
from baselines.rgb_mask2former.evaluate import compute_pixel_scores as _mask2former_pixel_scores
from baselines.rgb_mask2former.model import build_model as _build_mask2former_model
from baselines.weather_prediction.evaluate import WeatherEvalPair
from baselines.weather_prediction.model import WeatherPredictor

FrameKey = tuple[str, int]
TARGET_H, TARGET_W = 540, 960


# ---------------------------------------------------------------------------
# Learned MaxLogit detectors (segmentation + point cloud)
# ---------------------------------------------------------------------------


def _build_seg_model(num_classes: int) -> torch.nn.Module:
    model = deeplabv3_resnet50(weights=None, aux_loss=True)
    model.classifier[4] = torch.nn.Conv2d(256, num_classes, kernel_size=1)
    model.aux_classifier[4] = torch.nn.Conv2d(256, num_classes, kernel_size=1)
    return model


def _load_state(model: torch.nn.Module, ckpt: dict) -> None:
    state = {k.removeprefix("_orig_mod."): v for k, v in ckpt["model_state_dict"].items()}
    model.load_state_dict(state)


class _SegScoreDataset(Dataset):
    """Front-camera RGB resized to the seg model's input resolution."""

    def __init__(self, index: ScenarioIndex) -> None:
        self._index = index
        self._rgb = RGBDataset(index=index, direction="front")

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
        return {"rgb": rgb}


@torch.no_grad()
def run_seg_frame_scores(
    index: ScenarioIndex,
    ckpt: dict,
    device: torch.device,
    batch_size: int = 16,
    num_workers: int = 8,
    desc: str = "seg",
) -> dict[FrameKey, float]:
    """MaxLogit frame scores (max over pixels) for every frame in ``index``.

    ``max`` over bilinearly-upsampled pixel scores equals ``max`` at the model's
    native resolution, so we reduce at low resolution (identical result, cheaper).
    """
    model = _build_seg_model(ckpt["num_classes"])
    _load_state(model, ckpt)
    model = model.to(device).eval()

    ds = WithIdentifiers(_SegScoreDataset(index))
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=carlanomaly_collate_fn,
        persistent_workers=num_workers > 0,
    )

    scores: dict[FrameKey, float] = {}
    for batch in tqdm(loader, desc=desc, unit="batch"):
        images = batch["data"]["rgb"].to(device, non_blocking=True)
        logits = model(images)["out"]  # (B, C, h, w)
        # MaxLogit anomaly score: negative max-over-classes logit (higher = more
        # anomalous), matching the standalone rgb_segmentation baseline.
        pixel_scores = -logits.amax(dim=1)  # (B, h, w)
        frame = pixel_scores.amax(dim=(-1, -2)).cpu().tolist()  # (B,)
        timestep_ids = batch["timesteps"][:, 0].tolist()
        for sid, fid, s in zip(batch["scenario_id"], timestep_ids, frame):
            scores[(sid, int(fid))] = float(s)
    return scores


@torch.no_grad()
def run_point_frame_scores(
    index: ScenarioIndex,
    ckpt: dict,
    device: torch.device,
    batch_size: int = 8,
    num_workers: int = 8,
    desc: str = "point",
) -> dict[FrameKey, float]:
    """Mask4Former panoptic-confidence frame scores (max over real points) for
    every frame in ``index``. ``batch_size`` is a no-op (kept for call-site
    compatibility): Mask4Former processes one frame at a time, same as the
    standalone ``lidar_panoptic`` baseline it shares its scoring code with."""
    model = _build_panoptic_model(ckpt)
    model = model.to(device).eval()

    ds = WithIdentifiers(_PanopticEvalDataset(index))
    loader = DataLoader(
        ds,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=_panoptic_eval_collate,
        persistent_workers=num_workers > 0,
    )

    scores: dict[FrameKey, float] = {}
    for batch in tqdm(loader, desc=desc, unit="frame"):
        point_scores = compute_point_scores(model, batch, device)
        sid = batch["scenario_id"]
        fid = batch["timestep_id"]
        scores[(sid, int(fid))] = float(point_scores.max())
    return scores


# ---------------------------------------------------------------------------
# Modernized learned detectors: Mask2Former+RbA replaces the DeepLabV3 ``seg``
# detector above, and the FFP U-Net replaces the LiDAR/Mask4Former ``point``
# detector with a temporal one. ``run_seg_frame_scores``/``run_point_frame_scores``
# above are kept for reference/rollback but are no longer called by evaluate.py.
# ---------------------------------------------------------------------------

_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD = [0.229, 0.224, 0.225]


class _Mask2FormerScoreDataset(Dataset):
    """Front-camera RGB, resized + ImageNet-normalized for Mask2Former."""

    def __init__(self, index: ScenarioIndex) -> None:
        self._index = index
        self._rgb = RGBDataset(index=index, direction="front")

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
        rgb = _imagenet_normalize(rgb, _IMAGENET_MEAN, _IMAGENET_STD)
        return {"rgb": rgb}


@torch.no_grad()
def run_mask2former_frame_scores(
    index: ScenarioIndex,
    ckpt: dict,
    device: torch.device,
    batch_size: int = 8,
    num_workers: int = 8,
    score: str = "rba",
    desc: str = "mask2former",
) -> dict[FrameKey, float]:
    """RbA/MaxLogit frame scores (max over pixels) for every frame in ``index``,
    using an ``rgb_mask2former`` checkpoint. Replaces ``run_seg_frame_scores``
    (DeepLabV3) as the multimodal baseline's segmentation-based detector."""
    model = _build_mask2former_model(ckpt["num_classes"], pretrained=ckpt.get("pretrained"))
    state = {k.removeprefix("_orig_mod."): v for k, v in ckpt["model_state_dict"].items()}
    model.load_state_dict(state)
    model = model.to(device).eval()

    ds = WithIdentifiers(_Mask2FormerScoreDataset(index))
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=carlanomaly_collate_fn,
        persistent_workers=num_workers > 0,
    )

    scores: dict[FrameKey, float] = {}
    for batch in tqdm(loader, desc=desc, unit="batch"):
        images = batch["data"]["rgb"].to(device, non_blocking=True)
        scenario_ids = batch["scenario_id"]
        timestep_ids = batch["timesteps"][:, 0].tolist()
        pixel_scores = _mask2former_pixel_scores(model, images, score=score)
        frame = pixel_scores.amax(dim=(-1, -2)).cpu().tolist()
        for sid, fid, s in zip(scenario_ids, timestep_ids, frame):
            scores[(sid, int(fid))] = float(s)
    return scores


class _FFPScoreDataset(Dataset):
    """Rolling (context, target) clips for the FFP U-Net, same shape as
    ``frame_prediction/evaluate.py``'s ``EvalDataset``."""

    def __init__(self, rgb_ds: RGBDataset, context_frames: int) -> None:
        self._index = rgb_ds.index
        self._T = context_frames
        self._rgb = rgb_ds

    @property
    def index(self) -> ScenarioIndex:
        return self._index

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> dict:
        clip = self._rgb[idx]
        clip_small = F.interpolate(
            clip,
            size=(TARGET_H, TARGET_W),
            mode="bilinear",
            align_corners=False,
        )
        context = clip_small[: self._T].reshape(-1, TARGET_H, TARGET_W)
        target = clip_small[self._T]
        return {"context": context, "target": target}


@torch.no_grad()
def run_ffp_frame_scores(
    index: ScenarioIndex,
    ckpt: dict,
    device: torch.device,
    batch_size: int = 16,
    num_workers: int = 8,
    desc: str = "ffp",
) -> dict[FrameKey, float]:
    """Max-pixel squared prediction-error frame scores, using the
    ``frame_prediction`` (FFP U-Net) checkpoint. Replaces
    ``run_point_frame_scores`` (LiDAR/Mask4Former) as the multimodal
    baseline's temporal detector.

    ``index`` must have been built with ``clip_len == ckpt["context_frames"] + 1``
    (unlike the other detectors, which use ``clip_len=1``) so each item is a
    rolling (context, target) clip. FFP therefore cannot score a scenario's
    leading ``context_frames`` timesteps (no prior context yet) -- the
    returned dict simply omits those keys, and callers must supply a fallback
    for them (evaluate.py uses a normalized score of 0.0, i.e. "no signal").
    """
    context_frames = ckpt["context_frames"]
    model = UNetFFP(context_frames=context_frames)
    state = {k.removeprefix("_orig_mod."): v for k, v in ckpt["model_state_dict"].items()}
    model.load_state_dict(state)
    model = model.to(device).eval()

    rgb_ds = RGBDataset(index=index, direction="front")
    ds = WithIdentifiers(_FFPScoreDataset(rgb_ds, context_frames))
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=carlanomaly_collate_fn,
        persistent_workers=num_workers > 0,
    )

    scores: dict[FrameKey, float] = {}
    for batch in tqdm(loader, desc=desc, unit="batch"):
        context = batch["data"]["context"].to(device, non_blocking=True)
        target = batch["data"]["target"].to(device, non_blocking=True)
        scenario_ids = batch["scenario_id"]
        timestep_ids = batch["timesteps"][:, context_frames].tolist()
        pred = model(context)
        pixel_scores_small = (pred - target).pow(2).mean(dim=1)
        frame = pixel_scores_small.amax(dim=(-1, -2)).cpu().tolist()
        for sid, fid, s in zip(scenario_ids, timestep_ids, frame):
            scores[(sid, int(fid))] = float(s)
    return scores


# ---------------------------------------------------------------------------
# Rule-based detectors (collision + weather), no model
# ---------------------------------------------------------------------------


def collision_frame_scores(index: ScenarioIndex) -> dict[FrameKey, float]:
    """``1.0`` for any frame with a collision, ``0.0`` otherwise."""
    scores: dict[FrameKey, float] = {}
    for rec in index.records:
        sid = str(rec.path)
        coll_path = rec.path / "collisions.feather"
        coll_frames: set[int] = set()
        if coll_path.exists():
            df = pd.read_feather(coll_path)
            if "frame" in df.columns and len(df) > 0:
                coll_frames = {int(f) for f in df["frame"].values}
        for fid in range(rec.n_timesteps):
            scores[(sid, fid)] = 1.0 if fid in coll_frames else 0.0
    return scores


def weather_change_scale(index: ScenarioIndex) -> pd.Series:
    """Per-column std of the logged weather over every frame of ``index``
    (meant for the train split), restricted to columns that vary there.

    Columns constant in training (e.g. ``dust_storm``, ``scattering_intensity``)
    have no scale to measure a change against and are left out, as in the
    weather-prediction baseline.
    """
    weather = pd.concat([pd.read_feather(rec.path / "weather.feather") for rec in index.records])
    std = weather.std()
    return std[std > 1e-6]


def weather_change_frame_scores(index: ScenarioIndex, scale: pd.Series) -> dict[FrameKey, float]:
    """How far the logged weather has moved since the scenario's first
    timestep: the Euclidean norm of the change per column, in units of
    ``scale`` (see :func:`weather_change_scale`). Causal, ``0.0`` while the
    weather is unchanged, and growing with the size of the change.
    """
    cols = list(scale.index)
    scores: dict[FrameKey, float] = {}
    for rec in index.records:
        sid = str(rec.path)
        w = pd.read_feather(rec.path / "weather.feather")[cols]
        z = (w - w.iloc[0]) / scale
        for fid, v in enumerate(np.sqrt((z**2).sum(axis=1)).to_numpy()[: rec.n_timesteps]):
            scores[(sid, fid)] = float(v)
    return scores


@torch.no_grad()
def run_weather_predictions(
    index: ScenarioIndex,
    ckpt: dict,
    device: torch.device,
    batch_size: int = 128,
    num_workers: int = 8,
    data_root: Path | str = ".",
    cache_root: Path | None = None,
    desc: str = "weather-pred",
) -> pd.DataFrame:
    """The weather-prediction model's from-image weather estimate for every
    frame of ``index``, one row per frame (``scenario_id``, ``timestep_id``,
    then one column per target the model learned to vary, in units of the
    train-split std). Uses only the image, never the logged weather.

    Targets that are constant in training (e.g. ``dust_storm``) are dropped:
    the model never saw them vary, so their prediction carries no signal.
    """
    target_cols = ckpt["target_cols"]
    keep = [i for i, s in enumerate(ckpt["target_std"].tolist()) if s > 1e-6]
    model = WeatherPredictor(n_outputs=len(target_cols))
    state = {k.replace("_orig_mod.", ""): v for k, v in ckpt["model_state_dict"].items()}
    model.load_state_dict(state)
    model = model.to(device).eval()

    weather_ds = WeatherDataset(index=index)
    ds = WithIdentifiers(
        WeatherEvalPair(index, weather_ds, ckpt["target_idx"], ckpt["img_size"], Path(data_root), cache_root)
    )
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=carlanomaly_collate_fn,
        persistent_workers=num_workers > 0,
    )
    sids: list[str] = []
    fids: list[int] = []
    preds: list[np.ndarray] = []
    for batch in tqdm(loader, desc=desc, unit="batch"):
        p = model(batch["data"]["rgb"].to(device, non_blocking=True)).float()[:, keep]
        preds.append(p.cpu().numpy())
        sids += list(batch["scenario_id"])
        fids += [int(f) for f in batch["timesteps"][:, 0].tolist()]
    out = pd.DataFrame(np.concatenate(preds), columns=[target_cols[i] for i in keep])
    out.insert(0, "timestep_id", fids)
    out.insert(0, "scenario_id", sids)
    return out


def weather_predicted_change_scores(
    preds: pd.DataFrame,
    window: int,
    lag: int,
    segment_len: int | None = None,
) -> dict[FrameKey, float]:
    """How much the *predicted* weather has changed over the last ``lag`` frames:
    the norm of the difference between the mean prediction of the last
    ``window`` frames and that of the ``window`` frames ending ``lag`` frames
    earlier (``0.0`` for the first ``lag`` frames). Causal.

    Comparing smoothed predictions across a gap, rather than consecutive frames,
    is what makes this work: a weather change in CarlAnomaly ramps over ~50
    frames, so its per-frame step is far below the frame-to-frame jitter of the
    prediction. ``preds`` is the output of :func:`run_weather_predictions`.
    ``segment_len`` cuts each scenario into independent pieces of that length
    (used to make the long train scenarios comparable to 300-frame test ones).
    """
    cols = [c for c in preds.columns if c not in ("scenario_id", "timestep_id")]
    scores: dict[FrameKey, float] = {}
    for sid, g in preds.sort_values(["scenario_id", "timestep_id"]).groupby("scenario_id", sort=False):
        p, fids = g[cols].to_numpy(np.float64), g["timestep_id"].to_numpy()
        n = len(p) if segment_len is None else segment_len
        for a in range(0, len(p) - n + 1, n):
            seg = p[a : a + n]
            c = np.vstack([np.zeros((1, seg.shape[1])), np.cumsum(seg, axis=0)])
            hi = np.arange(1, n + 1)
            lo = np.maximum(hi - window, 0)
            mean = (c[hi] - c[lo]) / (hi - lo)[:, None]
            s = np.zeros(n)
            s[lag:] = np.linalg.norm(mean[lag:] - mean[:-lag], axis=1)
            for fid, v in zip(fids[a : a + n], s):
                scores[(sid, int(fid))] = float(v)
    return scores


@torch.no_grad()
def run_vjepa_frame_scores(
    index: ScenarioIndex,
    ckpt: dict,
    device: torch.device,
    context_slices: int = 8,
    reduction: str = "mean",
    batch_size: int = 1,
    num_workers: int = 4,
    desc: str = "vjepa",
) -> dict[FrameKey, float]:
    """V-JEPA 2 latent-prediction-error frame scores, exactly as
    ``vjepa_prediction/evaluate.py`` computes them: ``index`` must hold clips
    (``clip_len``/``stride`` as in that evaluation); frames scored by several
    overlapping clips get the mean, frames without context are absent."""
    from baselines.vjepa_prediction.evaluate import ClipDataset, clip_slice_scores
    from baselines.vjepa_prediction.model import DEFAULT_PRETRAINED, build_model

    model = build_model(ckpt.get("pretrained", DEFAULT_PRETRAINED))
    model.predictor.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in ckpt["model_state_dict"].items()})
    model = model.to(device).eval()
    ds = WithIdentifiers(ClipDataset(RGBDataset(index=index, direction="front"), model.config.crop_size))
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=carlanomaly_collate_fn,
        prefetch_factor=1 if num_workers > 0 else None,
    )
    tubelet = model.config.tubelet_size
    acc: dict[FrameKey, list] = defaultdict(list)
    for batch in tqdm(loader, desc=desc, unit="batch"):
        videos = batch["data"]["video"].to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            scores, targets = clip_slice_scores(model, videos, context_slices, reduction)
        scores = scores.float().cpu()
        for j, k in enumerate(targets):
            for b, (sid, start) in enumerate(zip(batch["scenario_id"], batch["timesteps"][:, 0].tolist())):
                for f in range(start + k * tubelet, start + (k + 1) * tubelet):
                    acc[(sid, f)].append(float(scores[j, b]))
    return {k: sum(v) / len(v) for k, v in acc.items()}


@torch.no_grad()
def run_weather_frame_scores(
    index: ScenarioIndex,
    ckpt: dict,
    device: torch.device,
    batch_size: int = 128,
    num_workers: int = 8,
    data_root: Path | str = ".",
    cache_root: Path | None = None,
    desc: str = "weather",
) -> dict[FrameKey, float]:
    """Weather-prediction-residual frame scores: normalized squared error
    between the model's from-image weather estimate and the true weather
    vector, summed over target columns (see
    ``baselines/weather_prediction/evaluate.py``). Higher = the visual scene
    looks less consistent with a normal weather trajectory."""
    target_cols = ckpt["target_cols"]
    target_idx = ckpt["target_idx"]
    target_mean = ckpt["target_mean"].to(device)
    target_std = ckpt["target_std"].to(device)
    img_size = ckpt["img_size"]

    model = WeatherPredictor(n_outputs=len(target_cols))
    state = {k.replace("_orig_mod.", ""): v for k, v in ckpt["model_state_dict"].items()}
    model.load_state_dict(state)
    model = model.to(device).eval()

    # Columns with zero variance on the training set (e.g. dust_storm, which is
    # always 0 in normal/train data) get target_std == 0. Dividing by (std + 1e-8)
    # then amplifies any nonzero test-time value ~1e8x, so a single such column
    # can blow the residual up to ~1e18 and swamp the other four. Exclude columns
    # the model was never trained to have nonzero variance in from the score.
    valid_cols = (target_std > 1e-6).float()

    weather_ds = WeatherDataset(index=index)
    ds = WithIdentifiers(WeatherEvalPair(index, weather_ds, target_idx, img_size, Path(data_root), cache_root))
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=carlanomaly_collate_fn,
        persistent_workers=num_workers > 0,
    )

    scores: dict[FrameKey, float] = {}
    for batch in tqdm(loader, desc=desc, unit="batch"):
        imgs = batch["data"]["rgb"].to(device, non_blocking=True)
        targets = batch["data"]["target"].to(device, non_blocking=True)
        timestep_ids = batch["timesteps"][:, 0].tolist()

        preds_norm = model(imgs).float()
        target_norm = (targets - target_mean) / (target_std + 1e-8)
        resid = (((preds_norm - target_norm) ** 2) * valid_cols).sum(dim=1)
        for sid, fid, s in zip(batch["scenario_id"], timestep_ids, resid.cpu().tolist()):
            scores[(sid, int(fid))] = float(s)
    return scores
