# CarlAnomaly — Baselines

Baseline anomaly-detection methods for the **CarlAnomaly** benchmark (multimodal
anomaly detection for autonomous driving, built on CARLA simulator data).

> **Baseline code only.** This repository depends on the
> [`carlanomaly`](https://github.com/carlanomaly/devkit) data-loading /
> evaluation framework and the CarlAnomaly dataset, neither of which is included
> here.

## Installation

```bash
pip install -r requirements.txt
```

This installs the [`carlanomaly`](https://github.com/carlanomaly/devkit)
dev kit (plus `torchvision` and `tqdm`). Download the dataset from the
[project website](https://carlanomaly.github.io/download/). Run the scripts from
the repository root, e.g.:

```bash
python baselines/rgb_segmentation/train.py --gpu 0 --batch-size 16
python baselines/rgb_segmentation/evaluate.py --gpu 0
```

## Baselines

| Dir | Method | Anomaly score |
|-----|--------|---------------|
| `rgb_segmentation/` | DeepLabV3-ResNet50 semantic segmentation | per-pixel **MaxLogit** (`-max_c logits`) |
| `lidar_segmentation/` | PointNet per-point segmentation (LiDAR) | per-point **MaxLogit** |
| `frame_prediction/` | U-Net future-frame prediction | per-pixel MSE (`(pred − target)²`) |
| `multimodal/` | late fusion of seg / point / collision / weather detectors | per-scenario quantile-then-max fusion |
| `weather_prediction/` | weather-prediction baseline | — |

Each baseline provides `train.py` and/or `evaluate.py` plus a `model.py`.

## Evaluation tiers

Scores are evaluated at four tiers — **sample** (pixel/point), **sensor**,
**observation**, and **scenario** — via the `carlanomaly.evaluator` module.

## Artifacts (not tracked)

Model weights (`*.pt`), score tables (`*.feather`), `results.json`,
`class_map.json`, and TensorBoard `runs/` are git-ignored; regenerate them with
the train/evaluate scripts.
