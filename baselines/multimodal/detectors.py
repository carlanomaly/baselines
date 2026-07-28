"""Per-frame anomaly detectors for the multi-modal max-fusion baseline.

Each public function returns a ``dict[(scenario_id, frame_id) -> float]`` of
per-frame anomaly scores:

- :func:`run_seg_frame_scores` / :func:`run_point_frame_scores` — learned MaxLogit-
  style detectors (reduced by ``max`` over the frame). Used to score an
  arbitrary index (e.g. the validation subset for normalization).
- :func:`collision_frame_scores` — ``1.0`` if any collision that frame.
- :func:`run_weather_frame_scores` — normalized squared residual between the
  weather-prediction model's from-image weather estimate and the true weather
  vector (see ``baselines/weather_prediction/evaluate.py``); a real, non-oracle
  detector, unlike a rule that reads the ground-truth weather delta directly.

``scenario_id`` is ``str(record.path)`` to match the keys used by the saved
sensor/observation score feathers of the other baselines.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.models.segmentation import deeplabv3_resnet50
from tqdm import tqdm

from carlanomaly.index import ScenarioIndex
from carlanomaly.datasets.rgb import RGBDataset
from carlanomaly.datasets.weather import WeatherDataset
from carlanomaly.datasets import WithIdentifiers, carlanomaly_collate_fn
from baselines.lidar_panoptic.evaluate import (
    EvalDataset as _PanopticEvalDataset,
    eval_collate as _panoptic_eval_collate,
    build_model as _build_panoptic_model,
    compute_point_scores,
)
from baselines.weather_prediction.evaluate import WeatherEvalPair
from baselines.weather_prediction.model import WeatherPredictor

FrameKey = Tuple[str, int]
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
            rgb.unsqueeze(0), size=(TARGET_H, TARGET_W),
            mode="bilinear", align_corners=False,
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
) -> Dict[FrameKey, float]:
    """MaxLogit frame scores (max over pixels) for every frame in ``index``.

    ``max`` over bilinearly-upsampled pixel scores equals ``max`` at the model's
    native resolution, so we reduce at low resolution (identical result, cheaper).
    """
    model = _build_seg_model(ckpt["num_classes"])
    _load_state(model, ckpt)
    model = model.to(device).eval()

    ds = WithIdentifiers(_SegScoreDataset(index))
    loader = DataLoader(
        ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
        pin_memory=True, collate_fn=carlanomaly_collate_fn, persistent_workers=num_workers > 0,
    )

    scores: Dict[FrameKey, float] = {}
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
) -> Dict[FrameKey, float]:
    """Mask4Former panoptic-confidence frame scores (max over real points) for
    every frame in ``index``. ``batch_size`` is a no-op (kept for call-site
    compatibility): Mask4Former processes one frame at a time, same as the
    standalone ``lidar_panoptic`` baseline it shares its scoring code with."""
    model = _build_panoptic_model(ckpt)
    model = model.to(device).eval()

    ds = WithIdentifiers(_PanopticEvalDataset(index))
    loader = DataLoader(
        ds, batch_size=1, shuffle=False, num_workers=num_workers,
        pin_memory=True, collate_fn=_panoptic_eval_collate, persistent_workers=num_workers > 0,
    )

    scores: Dict[FrameKey, float] = {}
    for batch in tqdm(loader, desc=desc, unit="frame"):
        point_scores = compute_point_scores(model, batch, device)
        sid = batch["scenario_id"]
        fid = batch["timestep_id"]
        scores[(sid, int(fid))] = float(point_scores.max())
    return scores


# ---------------------------------------------------------------------------
# Rule-based detectors (collision + weather), no model
# ---------------------------------------------------------------------------


def collision_frame_scores(index: ScenarioIndex) -> Dict[FrameKey, float]:
    """``1.0`` for any frame with a collision, ``0.0`` otherwise."""
    scores: Dict[FrameKey, float] = {}
    for rec in index.records:
        sid = str(rec.path)
        coll_path = rec.path / "collisions.feather"
        coll_frames: set[int] = set()
        if coll_path.exists():
            df = pd.read_feather(coll_path)
            if "frame" in df.columns and len(df) > 0:
                coll_frames = set(int(f) for f in df["frame"].values)
        for fid in range(rec.n_timesteps):
            scores[(sid, fid)] = 1.0 if fid in coll_frames else 0.0
    return scores


@torch.no_grad()
def run_weather_frame_scores(
    index: ScenarioIndex,
    ckpt: dict,
    device: torch.device,
    batch_size: int = 128,
    num_workers: int = 8,
    data_root: Path | str = ".",
    cache_root: Optional[Path] = None,
    desc: str = "weather",
) -> Dict[FrameKey, float]:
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

    weather_ds = WeatherDataset(index=index)
    ds = WithIdentifiers(
        WeatherEvalPair(index, weather_ds, target_idx, img_size, Path(data_root), cache_root)
    )
    loader = DataLoader(
        ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
        pin_memory=True, collate_fn=carlanomaly_collate_fn, persistent_workers=num_workers > 0,
    )

    scores: Dict[FrameKey, float] = {}
    for batch in tqdm(loader, desc=desc, unit="batch"):
        imgs = batch["data"]["rgb"].to(device, non_blocking=True)
        targets = batch["data"]["target"].to(device, non_blocking=True)
        timestep_ids = batch["timesteps"][:, 0].tolist()

        preds_norm = model(imgs).float()
        target_norm = (targets - target_mean) / (target_std + 1e-8)
        resid = ((preds_norm - target_norm) ** 2).sum(dim=1)
        for sid, fid, s in zip(batch["scenario_id"], timestep_ids, resid.cpu().tolist()):
            scores[(sid, int(fid))] = float(s)
    return scores
