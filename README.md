# CarlAnomaly — Baselines

Baseline anomaly-detection methods for the **CarlAnomaly** benchmark (multimodal
anomaly detection for autonomous driving, built on CARLA simulator data).

> **Baseline code only.** This repository depends on the
> [`carlanomaly`](https://github.com/carlanomaly/devkit) data-loading /
> evaluation framework and the CarlAnomaly dataset, neither of which is included
> here.

## Reproduce

```bash
# 1. Install the dev kit + baseline deps, and the baselines package itself.
pip install -r requirements.txt
pip install -e .

# 2. Fetch the pretrained checkpoints into baselines/<method>/checkpoints/.
./download_checkpoints.sh

# 3. Evaluate. The dataset auto-downloads to ./data on first run.
python baselines/rgb_segmentation/evaluate.py --gpu 0
```

Run every script from the repository root.

### Data

Each script downloads the dataset parts it needs (via the dev kit's
`ScenarioIndex(download=True)`) into the dataset root on first run, and skips
parts already present on later runs.

- `--data-root PATH` — where the dataset lives / is downloaded to (default
  `./data`).
- `--no-download` — assume the data is already present under `--data-root` and
  skip the download (e.g. on a prepared host or shared filesystem).

### Checkpoints

`download_checkpoints.sh` fetches the published checkpoints
(`rgb_segmentation`, `lidar_segmentation`, `frame_prediction`,
`lidar_panoptic`) into `baselines/<method>/checkpoints/`, where `evaluate.py`
looks for them. `multimodal` reuses the `rgb_segmentation` and
`lidar_panoptic` checkpoints directly, no separate download. The
`weather_prediction` baseline has no published checkpoint — train it locally.
Override the host with the `CARLANOMALY_BASE_URL` environment variable.

### Training

```bash
python baselines/rgb_segmentation/train.py --gpu 0 --batch-size 16
```

The `rgb_segmentation` and `lidar_segmentation` baselines share a class map,
committed at `baselines/rgb_segmentation/class_map.json`. Regenerate it with
`python baselines/rgb_segmentation/discover_classes.py` if the dataset's class
set ever changes. Frame prediction supports multi-GPU via `torchrun`.

### GPU selection

Scripts take `--gpu <index>`. To pin a specific device by UUID, set
`CUDA_VISIBLE_DEVICES=<UUID>` (which reindexes visible devices, so `--gpu 0` is
then correct).

## Baselines

| Dir | Method | Anomaly score |
|-----|--------|---------------|
| `rgb_segmentation/` | DeepLabV3-ResNet50 semantic segmentation | per-pixel **MaxLogit** (`-max_c logits`) |
| `lidar_segmentation/` | PointNet per-point segmentation (LiDAR) | per-point **MaxLogit** |
| `frame_prediction/` | U-Net future-frame prediction | per-pixel MSE (`(pred − target)²`) |
| `multimodal/` | late fusion of seg / point / collision / weather detectors | per-scenario quantile-then-max fusion |
| `weather_prediction/` | weather-prediction baseline | — |
| `lidar_panoptic/` | pretrained Mask4Former (4D panoptic LiDAR segmentation) | per-point negative panoptic confidence |

Each baseline provides `train.py` and/or `evaluate.py` plus a `model.py`.
`multimodal`'s point-cloud detector is `lidar_panoptic`'s Mask4Former model
(not `lidar_segmentation`'s PointNet) — see `baselines/multimodal/detectors.py`.

### `lidar_panoptic`

`lidar_panoptic/evaluate.py` scores a pretrained
[Mask4Former](https://github.com/YilmazKadir/Mask4Former) checkpoint (MIT
license). The model code is vendored at `baselines/_vendor/mask4former/` —
see that directory's `NOTICE.md` for provenance and attribution. A few things
worth knowing:

- requires `spconv-cu124`, `fpsample`, and `omegaconf` (already in
  `requirements.txt`) — spconv 2.x doesn't bind to PyTorch's C++ ABI, so this
  works fine alongside a much newer torch than the checkpoint was originally
  trained under;
- processes one frame at a time (no batching), so a full run across the test
  split takes several hours. Use `--sample-stride N` to evaluate every Nth
  frame for a quick preview before committing to a full run;
- uses single-frame inference even though the checkpoint was trained on
  2-sweep concatenated input — see the module docstring for the tradeoff.

## Evaluation tiers

Scores are evaluated at four tiers — **sample** (pixel/point), **sensor**,
**timestep**, and **scenario** — via the `carlanomaly.evaluator` module.

## Artifacts (not tracked)

Model weights (`*.pt`), score tables (`*.feather`), `results.json`, and
TensorBoard `runs/` are git-ignored; regenerate them with the train/evaluate
scripts.
