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

# 3. Evaluate. --download fetches the dataset parts the script needs into ./data.
python baselines/rgb_segmentation/evaluate.py --gpu 0 --download
```

Run every script from the repository root.

### Data

The scripts read the dataset from `--data-root`. Without `--download` they
expect the parts they need to be there already and stop with an error naming the
missing parts; with it, they fetch those parts first (via the dev kit). Parts
already present, whether fetched by the dev kit or extracted by hand, are never
downloaded again.

- `--data-root PATH` — where the dataset lives / is downloaded to (default
  `./data`).
- `--download` — download missing dataset parts into `--data-root` before
  running.

### Checkpoints

`download_checkpoints.sh` fetches the published checkpoints
(`rgb_segmentation`, `lidar_segmentation`, `frame_prediction`,
`lidar_panoptic`) into `baselines/<method>/checkpoints/`, where `evaluate.py`
looks for them. `multimodal` reuses the `rgb_mask2former` and
`frame_prediction` checkpoints directly, no separate download. The
`rgb_mask2former`, `vjepa_prediction` and `weather_prediction` baselines have
no published checkpoint — train them locally.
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
| `rgb_mask2former/` | Mask2Former-Swin semantic segmentation | per-pixel **RbA** (`-Σ_k tanh f_k`) |
| `lidar_segmentation/` | PointNet per-point segmentation (LiDAR) | per-point **MaxLogit** |
| `frame_prediction/` | U-Net future-frame prediction | per-pixel MSE (`(pred − target)²`) |
| `multimodal/` | late fusion of seg / point / collision / weather detectors | per-scenario quantile-then-max fusion |
| `weather_prediction/` | weather-prediction baseline | — |
| `lidar_panoptic/` | pretrained Mask4Former (4D panoptic LiDAR segmentation) | per-point negative panoptic confidence |

Each baseline provides `train.py` and/or `evaluate.py` plus a `model.py`.
`multimodal`'s point-cloud detector is `lidar_panoptic`'s Mask4Former model
(not `lidar_segmentation`'s PointNet) — see `baselines/multimodal/detectors.py`.

### `rgb_mask2former`

`rgb_mask2former` pairs a [Mask2Former](https://arxiv.org/abs/2112.01527)
semantic-segmentation model with the **RbA** ("Rejected by All",
[Nayal et al., ICCV 2023](https://arxiv.org/abs/2211.14293)) anomaly score, a
strong entry on the SegmentMeIfYouCan / Fishyscapes leaderboards. Mask2Former
comes from HuggingFace `transformers`, so unlike `lidar_panoptic` there is
nothing vendored. A few things worth knowing:

- **RbA needs no outlier supervision.** It reads Mask2Former's per-query class
  distributions as one-vs-all classifiers and calls a pixel anomalous when
  every known class rejects it, so `train.py` is ordinary closed-set
  segmentation — the same task `rgb_segmentation` trains DeepLabV3 on. Only the
  inference-time score differs.
- **Two arms.** The default scores a checkpoint trained on CarlAnomaly;
  `--zero-shot` scores the published Cityscapes weights instead. The gap
  between them measures the sim-to-real gap. Training in-domain matters because
  closed-set mIoU is invariant to monotone rescaling of the logits while RbA
  and MaxLogit are functions of logit magnitude — a good zero-shot mIoU would
  not show that the *anomaly scores* transfer. `--zero-shot` skips closed-set
  mIoU, since the 19 Cityscapes classes do not map onto CarlAnomaly's 29.
- **`--score maxlogit`** applies `rgb_segmentation`'s older scoring rule to the
  same semantic map, which separates the effect of the backbone from the effect
  of the scoring rule.
- HuggingFace publishes no ResNet-50 Mask2Former (the Cityscapes-semantic
  lineup is Swin-only), so there is no strictly backbone-matched comparison
  against DeepLabV3-ResNet50; Swin-T is the closest in scale.
- no published checkpoint — train it locally with `train.py`.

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
