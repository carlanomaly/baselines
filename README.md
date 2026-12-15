<div align="center">

# CarlAnomaly Baselines

**Training and evaluation code for the anomaly detectors in the CarlAnomaly paper.**

[![arXiv](assets/badges/arxiv.svg)](https://arxiv.org/abs/2612.06583)
[![WACV 2027](assets/badges/wacv-2027.svg)](#citation)
[![Website](assets/badges/website.svg)](https://carlanomaly.de)
[![Dev kit](assets/badges/devkit.svg)](https://github.com/carlanomaly/devkit)
[![Python 3.11+](assets/badges/python-3.11.svg)](https://www.python.org/)
[![PyTorch](assets/badges/pytorch.svg)](https://pytorch.org/)
[![License: MIT](assets/badges/license-mit.svg)](LICENSE)

<img src="assets/evaluation-levels.png" alt="CarlAnomaly evaluates anomaly detectors at four levels: samples (pixels or LiDAR points), sensors, timesteps and whole scenarios" width="100%">

</div>

## What is this?

[CarlAnomaly](https://carlanomaly.de) is a benchmark for multimodal anomaly detection in autonomous
driving, recorded in the CARLA simulator. This repository contains the baselines from the paper:
detectors that are trained on normal drives only and then score the test drives at the four levels
shown above. Dataset loading and evaluation come from the
[dev kit](https://github.com/carlanomaly/devkit), so the numbers are computed exactly as for any
other method on the benchmark.

| Baseline | Input | Anomaly score | Sample | Sensor | Timestep | Scenario |
|---|---|---|:-:|:-:|:-:|:-:|
| [`rgb_deeplabv3`](baselines/rgb_deeplabv3) | front camera | DeepLabV3 segmentation, MaxLogit | 79.1 | 48.9 | 42.4 | 48.8 |
| [`rgb_mask2former`](baselines/rgb_mask2former) | front camera | Mask2Former segmentation, RbA | 42.4 | 64.4 | 58.8 | 58.4 |
| [`lidar_panoptic`](baselines/lidar_panoptic) | LiDAR (2 scans) | Mask4Former segmentation, MaxLogit | 56.6 | 48.4 | 48.8 | 46.2 |
| [`frame_prediction`](baselines/frame_prediction) | front camera (4 past frames) | next-frame prediction error | 73.6 | 49.9 | 49.8 | 59.0 |
| [`rgb_vjepa`](baselines/rgb_vjepa) | front camera (clip) | V-JEPA 2 latent prediction error | – | 56.0 | 62.4 | 65.9 |
| [`multimodal`](baselines/multimodal) | camera + vehicle data | late fusion with collision and weather detectors | – | – | 69.6 | 69.0 |

AUROC (%) pooled over the whole test split, as in Table 3 of the paper. `weather_prediction` is
the weather detector used inside `multimodal`.

## Setup

```bash
git clone https://github.com/carlanomaly/baselines.git && cd baselines
conda create -n carlanomaly python=3.11 && conda activate carlanomaly
pip install -r requirements.txt   # dev kit + baseline dependencies
pip install -e .                  # makes baselines.<method> importable
./download_checkpoints.sh         # published weights into baselines/<method>/checkpoints/
```

Run every script from the repository root. Scripts read the dataset from `--data-root` (default
`./data`). Add `--download` to fetch any missing dataset parts there first; without it, a missing
part stops the script with a message saying which one. Parts you downloaded or extracted yourself
are never fetched again.

## Evaluate

```bash
python baselines/rgb_deeplabv3/evaluate.py --gpu 0 --data-root /data/carlanomaly
```

Each run writes `results*.json` (all metrics, overall and per anomaly type) and
`scores_{sensor,timestep,scenario}*.feather` (the raw scores) next to its script (`lidar_panoptic`
adds `_w{window}_{score}`, e.g. `_w2_maxlogit`, to the names). These are the
commands behind the paper's numbers:

```bash
python baselines/rgb_deeplabv3/evaluate.py
python baselines/rgb_mask2former/evaluate.py --out-suffix _swinl_full_rba
python baselines/lidar_panoptic/evaluate.py          # several hours; --sample-stride 10 for a preview
python baselines/frame_prediction/evaluate.py
python baselines/rgb_vjepa/evaluate.py --out-suffix _indomain_mean
python baselines/multimodal/evaluate.py              # last: reuses the scores of the runs above
```

`multimodal` reads the Mask2Former and V-JEPA score files under these names, so keep the suffixes.

## Train

You only need this to retrain a model: `download_checkpoints.sh` already fetches the weights behind
the paper's results for every baseline. Each `train.py` saves its checkpoint where `evaluate.py`
looks for it, replacing the downloaded one:

```bash
python baselines/rgb_deeplabv3/train.py --gpu 0
python baselines/rgb_mask2former/train.py --gpu 0     # ~11 h on one GPU; --stride 10 for a quick run
python baselines/rgb_vjepa/train.py --gpu 0
python baselines/frame_prediction/train.py --gpu 0    # or torchrun --nproc_per_node=4 ... for several GPUs
python baselines/weather_prediction/train.py --gpu 0   # faster after weather_prediction/cache_images.py
```

The Mask4Former checkpoint for `lidar_panoptic` was trained outside this repository. Every
`train.py` holds out the same 5% of the training drives for validation, and `multimodal`
calibrates on exactly those, so keep the default `--val-fraction`.

<details>
<summary><b>Notes on individual baselines</b></summary>

- **`rgb_mask2former`** fine-tunes a Cityscapes-pretrained Mask2Former (Swin-L, from HuggingFace
  `transformers`) on ordinary closed-set segmentation and scores pixels with RbA
  ([Nayal et al., ICCV 2023](https://arxiv.org/abs/2211.14293)), which needs no outlier data.
  `--zero-shot` scores the Cityscapes weights without fine-tuning; `--score maxlogit` swaps in
  DeepLabV3's scoring rule.
- **`lidar_panoptic`** uses [Mask4Former](https://github.com/YilmazKadir/Mask4Former) (MIT),
  vendored in `baselines/_vendor/mask4former/` (see its `NOTICE.md`). It feeds two consecutive,
  ego-motion-compensated scans, as the model was trained, and scores the points of the current one.
  It processes one frame at a time; split long runs over GPUs with `--num-shards N --shard i`, then
  combine them with `--merge --num-shards N`.
- **`multimodal`** is a diagnostic late-fusion baseline. It takes the per-timestep maximum of
  four detectors: Mask2Former-RbA and V-JEPA 2 scores, normalized on held-out normal drives; a
  collision detector; and a weather detector, a ResNet-18 (`weather_prediction`) that predicts
  the weather from the front image and fires when its smoothed prediction changes more than it
  ever does on held-out normal drives. Scenario scores fuse the 95th percentile of the two
  learned detectors with the maximum of the two event detectors.
- **GPU selection:** `--gpu N` counts the *visible* devices; use `CUDA_VISIBLE_DEVICES` to choose
  which physical GPUs are visible.

</details>

`scripts/` holds the analyses behind some of the paper's figures (detection delay, FFP examples,
traffic-light depth). They read the cached score files above and take `--data-root` like the
baselines.

## Citation

```bibtex
@misc{kirchheim2026carlanomaly,
  title         = {CarlAnomaly: A Large-Scale Multimodal Anomaly Detection Benchmark for Autonomous Driving},
  author        = {Konstantin Kirchheim and Theo Langer and Max Peter Ronecker and Benjamin Noack and Daniel Watzenig and Frank Ortmeier},
  year          = {2026},
  eprint        = {2612.06583},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.06583}
}
```

## License

The code is released under the [MIT License](LICENSE); vendored third-party code keeps its own
license (see `baselines/_vendor/`). The CarlAnomaly dataset is released under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
