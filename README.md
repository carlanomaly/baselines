# CarlAnomaly — Baselines

Baseline anomaly-detection methods for the **CarlAnomaly** benchmark (multimodal
anomaly detection for autonomous driving, built on CARLA simulator data).

> **Baseline code only.** This repository depends on the
> [`carlanomaly`](https://github.com/carlanomaly/carlanomaly) data-loading /
> evaluation framework and the CarlAnomaly dataset, neither of which is included
> here.

## Installation

```bash
pip install -r requirements.txt
```

This installs the [`carlanomaly`](https://github.com/carlanomaly/carlanomaly)
dev kit (plus `torchvision` and `tqdm`). Download the dataset from the
[project website](https://carlanomaly.github.io/download/). Run the scripts from
the repository root, e.g.:

```bash
python baselines/msp/train.py --gpu 0 --batch-size 16
python baselines/msp/evaluate.py --gpu 0
```

## Baselines

| Dir | Method | Anomaly score |
|-----|--------|---------------|
| `msp/` | DeepLabV3-ResNet50 semantic segmentation | per-pixel **MaxLogit** (`-max_c logits`) |
| `pointnet/` | PointNet per-point segmentation (LiDAR) | per-point **MaxLogit** |
| `ffp/` | U-Net future-frame prediction | per-pixel MSE (`(pred − target)²`) |
| `multimodal/` | late fusion of seg / point / collision / weather detectors | per-scenario quantile-then-max fusion |
| `weather_pred/` | weather-prediction baseline | — |

Each baseline provides `train.py` and/or `evaluate.py` plus a `model.py`.

## Evaluation tiers

Scores are evaluated at four tiers — **sample** (pixel/point), **sensor**,
**observation**, and **scenario** — via the `carlanomaly.evaluator` module.

## Artifacts (not tracked)

Model weights (`*.pt`), score tables (`*.feather`), `results.json`,
`class_map.json`, and TensorBoard `runs/` are git-ignored; regenerate them with
the train/evaluate scripts.
