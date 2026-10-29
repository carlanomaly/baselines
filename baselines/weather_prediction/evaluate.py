"""Evaluate the weather predictor: per-column MAE/RMSE on normal test frames,
plus a standalone anomaly-detection score over the full test split.

The anomaly score is the normalized squared prediction residual (image ->
predicted weather vs true weather), summed over target columns — a frame
where the model's from-image weather estimate is far off is scored as more
anomalous. This is a real, non-oracle detector (unlike ``multimodal``'s
rule-based ``weather_frame_scores``, which reads the ground-truth weather
delta directly); it's expected to do best on ``change-weather``, the
scenario type it's actually built to catch.

Usage:
    python baselines/weather_prediction/evaluate.py [--gpu 0] [--batch-size 128]
    python baselines/weather_prediction/evaluate.py --cache-root ./weather_cache_rgb224
"""

from __future__ import annotations

import argparse
import json
import pprint
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.io import read_image, ImageReadMode
from torchvision.transforms.functional import resize, center_crop, normalize
from tqdm import tqdm

from carlanomaly.index import ScenarioIndex
from carlanomaly.datasets.weather import WeatherDataset
from carlanomaly.datasets import WithIdentifiers, carlanomaly_collate_fn
from carlanomaly.evaluator import TimestepEvaluator, ScenarioEvaluator
from baselines.weather_prediction.model import WeatherPredictor

DEFAULT_DATA_ROOT = Path("./data")
_HERE = Path(__file__).resolve().parent
CHECKPOINT_DIR = _HERE / "checkpoints"
CKPT_PATH = CHECKPOINT_DIR / "weather_resnet18.pt"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


class WeatherEvalPair(Dataset):
    def __init__(
        self,
        index: ScenarioIndex,
        weather_ds: WeatherDataset,
        target_idx: list[int],
        img_size: int,
        data_root: Path,
        cache_root: Path | None = None,
    ) -> None:
        self._index = index
        self._weather = weather_ds
        self._target_idx = target_idx
        self._img_size = img_size
        self._data_root = data_root
        self._cache_root = cache_root

    @property
    def index(self) -> ScenarioIndex:
        return self._index

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> dict:
        rec, _ = self._index[idx]
        frame = self._index.timesteps_for(idx)[0]
        weather = self._weather[idx].squeeze(0)
        target = weather[self._target_idx]

        cached_path = (
            self._cache_root / rec.path.relative_to(self._data_root) / "rgb-front" / f"{frame:06d}.jpg"
            if self._cache_root is not None else None
        )
        if cached_path is not None and cached_path.exists():
            img = read_image(str(cached_path), ImageReadMode.RGB).float().div_(255.0)
        else:
            img_path = rec.path / "rgb-front" / f"{frame:06d}.jpg"
            arr = np.array(Image.open(img_path).convert("RGB"), dtype=np.float32) / 255.0
            img = torch.from_numpy(arr).permute(2, 0, 1)
            img = resize(img, [self._img_size], antialias=True)
            img = center_crop(img, [self._img_size, self._img_size])

        img = normalize(img, IMAGENET_MEAN, IMAGENET_STD)
        return {"rgb": img, "target": target}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=16)
    parser.add_argument("--cache-root", type=str, default=None,
                        help="optional fast-storage cache of pre-resized 224x224 frames "
                             "(see cache_images.py); falls back to the slow path if unset")
    parser.add_argument("--stride", type=int, default=1,
                        help="frame stride within each scenario; must match the stride "
                             "used to build --cache-root if a cache is used")
    parser.add_argument("--data-root", type=str, default=str(DEFAULT_DATA_ROOT),
                        help="dataset root (contains train/ and test/); created on download")
    parser.add_argument("--download", action="store_true",
                        help="download missing dataset parts into --data-root first")
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    if not CKPT_PATH.exists():
        raise SystemExit(
            f"Checkpoint not found: {CKPT_PATH}\n"
            f"The weather baseline has no published checkpoint — train it with "
            f"train.py first."
        )
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    target_cols: list[str] = ckpt["target_cols"]
    target_idx: list[int]  = ckpt["target_idx"]
    target_mean: torch.Tensor = ckpt["target_mean"]
    target_std: torch.Tensor  = ckpt["target_std"]
    img_size: int = ckpt["img_size"]

    model = WeatherPredictor(n_outputs=len(target_cols))
    state = {k.replace("_orig_mod.", ""): v for k, v in ckpt["model_state_dict"].items()}
    model.load_state_dict(state)
    model = torch.compile(model)
    model.eval().to(device)

    data_root = Path(args.data_root)
    cache_root = Path(args.cache_root) if args.cache_root else None
    if cache_root is not None and not cache_root.exists():
        print(f"Warning: cache root {cache_root} not found — using slow path.", flush=True)
        cache_root = None

    print("Building dataset index (test) …", flush=True)
    weather_ds = WeatherDataset(root=data_root, split="test", clip_len=1, stride=args.stride,
                               download=args.download)
    index = weather_ds.index
    print(f"Total frames: {len(index)}", flush=True)

    eval_ds = WithIdentifiers(WeatherEvalPair(index, weather_ds, target_idx, img_size, data_root, cache_root))

    loader = DataLoader(
        eval_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=carlanomaly_collate_fn,
        prefetch_factor=4,
        persistent_workers=True,
    )

    n_cols = len(target_cols)
    sum_se = torch.zeros(n_cols)
    sum_ae = torch.zeros(n_cols)
    n_normal = 0

    timestep_eval = TimestepEvaluator()
    scenario_eval = ScenarioEvaluator()
    target_mean_d = target_mean.to(device)
    target_std_d = target_std.to(device)
    # Columns with zero variance on the training set (e.g. dust_storm, always 0
    # in normal/train data) get target_std == 0; dividing by (std + 1e-8) then
    # amplifies any nonzero test-time value ~1e8x, swamping the other columns'
    # contribution to the residual. Exclude them from the anomaly score.
    valid_cols_d = (target_std_d > 1e-6).float()

    with torch.no_grad():
        for batch in tqdm(loader, unit="batch"):
            imgs = batch["data"]["rgb"].to(device, non_blocking=True)
            targets = batch["data"]["target"].to(device, non_blocking=True)
            sids = batch["scenario_id"]
            fids = batch["timesteps"][:, 0].tolist()

            with torch.amp.autocast("cuda"):
                preds_norm = model(imgs).float()

            target_norm = (targets - target_mean_d) / (target_std_d + 1e-8)
            # Anomaly score: normalized squared residual, summed over columns
            # (unitless — combines columns on very different raw scales).
            resid = (((preds_norm - target_norm) ** 2) * valid_cols_d).sum(dim=1)
            timestep_eval.update(resid.cpu().tolist(), sids, fids)

            is_normal = ["/test/normal/" in s for s in sids]
            if any(is_normal):
                mask = torch.tensor(is_normal, device=device)
                preds = preds_norm * (target_std_d + 1e-8) + target_mean_d
                sum_se += ((preds - targets)[mask] ** 2).sum(0).cpu()
                sum_ae += (preds - targets)[mask].abs().sum(0).cpu()
                n_normal += int(mask.sum().item())

    for sid, score in timestep_eval.max_per_scenario().items():
        scenario_eval.update(score, sid)

    mse  = sum_se / n_normal
    mae  = sum_ae / n_normal
    rmse = mse.sqrt()

    print("\nRegression quality on normal test frames:")
    print(f"{'Column':<30} {'MAE':>10} {'RMSE':>10}")
    print("-" * 52)
    for i, col in enumerate(target_cols):
        print(f"{col:<30} {mae[i].item():>10.4f} {rmse[i].item():>10.4f}")
    print("-" * 52)
    print(f"{'Mean':<30} {mae.mean().item():>10.4f} {rmse.mean().item():>10.4f}")

    results = {
        "regression": {
            "per_column_mae": {col: mae[i].item() for i, col in enumerate(target_cols)},
            "per_column_rmse": {col: rmse[i].item() for i, col in enumerate(target_cols)},
            "n_normal_frames": n_normal,
        },
        "timestep": timestep_eval.compute(),
        "scenario": scenario_eval.compute(),
    }

    print("\n" + "=" * 60)
    print("Weather-Prediction-Residual Anomaly Detection Results")
    print("=" * 60)
    pprint.pprint(results, width=80)

    out_path = _HERE / "results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out_path}")

    timestep_eval.to_dataframe().to_feather(_HERE / "scores_timestep.feather")
    scenario_eval.to_dataframe().to_feather(_HERE / "scores_scenario.feather")
    print(f"Score DataFrames saved to {_HERE}", flush=True)


if __name__ == "__main__":
    main()
