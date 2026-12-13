<div align="center">

# RefineFormer3D

**Lightweight hierarchical transformer for 3D medical image segmentation**

[![arXiv](https://img.shields.io/badge/arXiv-2602.16320-b31b1b.svg)](https://arxiv.org/abs/2602.16320)
![Python](https://img.shields.io/badge/python-3.9%2B-3776AB.svg?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C.svg?logo=pytorch&logoColor=white)
![Params](https://img.shields.io/badge/params-2.94M-success.svg)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Shifted-window 3D attention · GhostConv3D · low-rank Mix-FFN · refined multi-scale decoder · profiler and fused Triton kernels

</div>

---

> **RefineFormer3D: Efficient 3D Medical Image Segmentation via Adaptive Multi-Scale Transformer with Cross Attention Fusion**
> Kavyansh Tyagi, Vishwas Rathi, Puneet Goyal. *arXiv:2602.16320*, 2026.

RefineFormer3D segments brain-tumour MRI (BraTS) with only **2.94 M parameters** (4.88 M with plain Conv3D).
This repository holds the model, the BraTS preprocessing pipeline, the training and evaluation code, and a
[profiler with fast-inference options](#profiling-and-fast-inference). No data and no trained weights are included.

## Contents

[Architecture](#architecture) · [Results](#results) · [Installation](#installation) · [Data](#data-preparation) ·
[Training](#training) · [Improved recipe](#improved-recipe-optional) · [Evaluation](#evaluation) · [Python API](#python-api) · [Configuration](#configuration) ·
[Implementation notes](#implementation-notes) · [Profiling](#profiling-and-fast-inference) · [Layout](#repository-layout) · [Tests](#tests) · [Citation](#citation)

## Architecture

```
 4-channel MRI  [B, 4, D, H, W]
        │
        ▼
 ┌──────────────────────── HierarchicalEncoder3D ────────────────────────┐
 │  PatchEmbed3D → [TransformerBlock3D × depth]   stage 1   (1/2,  C=32)  │──┐
 │  PatchEmbed3D → [TransformerBlock3D × depth]   stage 2   (1/4,  C=96)  │──┤
 │  PatchEmbed3D → [TransformerBlock3D × depth]   stage 3   (1/8,  C=128) │──┤ skips
 │  PatchEmbed3D → [TransformerBlock3D × depth]   stage 4   (1/16, C=256) │──┤
 └────────────────────────────────────────────────────────────────────────┘  │
        │                                                                    │
        ▼                                                                    ▼
 ┌─────────────────────── RefinedDecoderHead3D ──────────────────────────────────┐
 │  CrossFuse + refinement  ×3   →   final ×2 up-stage   →   1×1×1 classifier     │
 └─────────────────────────────────────────────────────────────────────────────────┘
        │
        ▼
 logits  [B, 4, D, H, W]
```

| Component | What it does |
|---|---|
| `PatchEmbed3D` | stride-2 (Ghost)conv, depth-wise positional conv, LayerNorm |
| `TransformerBlock3D` | pre-norm attention followed by `MixFFN3D`; the attention is shifted-window softmax with 3D relative position bias, or optionally global linear attention (`window` / `linear` / `window_linear`) |
| `MixFFN3D` | low-rank token MLP, mixed spatially by a 3×3×3 depth-wise conv |
| `HierarchicalEncoder3D` | four stages at 1/2, 1/4, 1/8 and 1/16 resolution; gradient-checkpointed during training |
| `RefinedDecoderHead3D` | three skip-fusion stages (`CrossFuse` + refinement conv), a final ×2 stage, main and two auxiliary heads |
| `GhostConv3D` | half of the output channels come from a cheap depth-wise conv, which roughly halves the conv cost |

Inputs of any spatial size are zero-padded internally to a size the attention windows tile (multiples of 16 / 32 / 32
by default), and the logits are cropped back.

## Results

BraTS, Dice (%) as reported in the paper. WT / TC / ET = whole tumour / tumour core / enhancing tumour.

| Variant | Params | Avg | WT | TC | ET |
|---|:---:|:---:|:---:|:---:|:---:|
| RefineFormer3D (GhostConv3D) | 2.94 M | 85.9 | 91.5 | 85.2 | 80.6 |
| RefineFormer3D (Conv3D) | 4.87 M | 86.2 | 91.8 | 85.6 | 81.3 |

ACDC mean Dice: 93.44 (GhostConv3D), 94.88 (Conv3D).

These are the paper's figures; this repository does not ship the data or weights that produced them. What the test
suite does verify is that the architecture reproduces the original implementation exactly (identical outputs, 2.940 M /
4.881 M parameters), see [Tests](#tests).

## Installation

```bash
git clone https://github.com/KAVYANSHTYAGI/RefineFormer3D.git
cd RefineFormer3D
python -m venv .venv && source .venv/bin/activate     # or use conda
pip install -e ".[dev]"                                # install the PyTorch build for your CUDA first
```

## Data preparation

**1. Get BraTS 2017** in Medical Segmentation Decathlon layout (`Task01_BrainTumour`, 484 labelled cases) from the
[official source](http://medicaldecathlon.com/):

```
<raw-root>/imagesTr/BRATS_001_0000.nii.gz    # FLAIR
                    BRATS_001_0001.nii.gz    # T1
                    BRATS_001_0002.nii.gz    # T1ce
                    BRATS_001_0003.nii.gz    # T2
<raw-root>/labelsTr/BRATS_001.nii.gz
```

**2. Preprocess:**

```bash
rf3d-preprocess --raw-root /path/to/Task01_BrainTumour --out-root data/BRATS_SPLIT --workers 8
```

Per case: reorient to RAS+ → z-score each modality over its non-zero voxels → centre-crop to 128³
(`[56:184, 56:184, 13:141]` for 240×240×155 volumes) → axes ordered (D, H, W) → label 4 remapped to 3.

```
data/BRATS_SPLIT/train_npy/<case>/image.npy    # float32 [4, 128, 128, 128]
data/BRATS_SPLIT/train_npy/<case>/label.npy    # uint8   [128, 128, 128], classes {0, 1, 2, 3}
data/BRATS_SPLIT/val_npy/...
```

**Split and crop.** Cases are divided into **411 training / 73 validation** cases (the BraTS-2017 lists bundled
with the SegFormer3D repository, shipped here as package data). Training and evaluation both operate on the 128³
centre crop. Pass `--train-csv` / `--val-csv` (a `case_name` column) to use your own split.

Preprocessing is resumable, reports failing cases without aborting, and writes a `preprocess_manifest.json` per split.

## Training

```bash
rf3d-train --config configs/brats.yaml                                             # GhostConv3D, 2.94 M
rf3d-train --config configs/brats_conv.yaml                                        # Conv3D, 4.88 M
rf3d-train --config configs/brats.yaml --set train.epochs=100 data.batch_size=2    # override any entry
```

Outputs go to `train.output_dir` (default `runs/refineformer3d_brats/`):

| File | Content |
|---|---|
| `best.pt` | checkpoint with the highest mean WT/TC/ET Dice on the validation set |
| `last.pt` | latest state; re-running the same command resumes from it |
| `history.jsonl` · `config.json` · `train.log` | per-epoch metrics, resolved config, log |

**Defaults:** AdamW (lr 2e-4, weight decay 1e-5) with one cosine decay to 1e-9 · fp16 autocast · batch size 4 · 300 epochs.
**Loss:** 1.8 · Dice + 1.0 · focal Tversky + 1.0 · class-weighted CE + 1.0 · smoothness (weights = inverse voxel
frequency). **Augmentation:** random flip, 90° rotation, Gaussian noise. Add `model.deep_supervision=true` to also
supervise the two auxiliary decoder heads (`loss.aux_weight`, default 0.4).

## Improved recipe (optional)

`configs/brats_plus.yaml` switches on every optional refinement below. Nothing changes unless you ask for it: the
default config and the default model are exactly the paper model (verified against the original code).

```bash
rf3d-train --config configs/brats_plus.yaml
```

**Why a stride-2 stem needs help.** The network sees the input through a stride-2 convolution, so a one-voxel shift of
the input can change which voxels the first features see, and thin structures such as the enhancing rim are only
represented at half resolution. The refinements below address this directly.

| Switch | What it does | Cost |
|---|---|---|
| `model.full_res_path` | adds a full-resolution detail branch (one stride-1 conv on the raw input) and fuses it into the final stage, so the prediction is made from voxel-accurate features instead of up-sampled half-resolution ones | +11.5k parameters (2.940M → 2.952M) |
| `model.attention` | token mixer, swappable per run and per stage: `window` (paper), `linear` (global linear attention), `window_linear` (both, see below) | `window_linear`: +4 parameters |
| `model.antialias` | fixed low-pass filter before down-sampling (the strided patch embeddings of stages 2–4), so features change little under a one-voxel shift | no parameters |
| `augment.spatial_p` (+ `scale_range`, `rotate_deg`, `translate_vox`, `elastic_alpha`) | random scale, small rotation, translation (including odd-voxel shifts) and mild elastic deformation | data-loader time |
| `augment.gamma_p`, `augment.intensity_p` | per-modality gamma and contrast / brightness changes; the zero background is left untouched | data-loader time |
| `loss.region_dice_weight` | soft Dice directly on WT / TC / ET, the quantities the metric scores | none |
| `train.ema_decay` | exponential moving average of the weights; the EMA weights are validated and stored in `best.pt` | one extra model copy |
| `optim.warmup_epochs` | linear learning-rate warm-up before the cosine | none |
| `model.deep_supervision` | also supervises the two auxiliary decoder heads (`loss.aux_weight`) | none at inference |

**Swappable attention.** The token mixer of each encoder stage is a config switch (`model.attention`, applied to the stages
in `model.linear_stages`, default all four; the others keep window attention):

| `model.attention` | Mixer | Notes |
|---|---|---|
| `window` (default) | shifted-window softmax attention with relative position bias | the paper model |
| `linear` | global linear attention, `phi(Q)(phi(K)^T V)` with `phi = elu + 1` | every voxel sees the whole volume at cost linear in the voxel count; no relative bias |
| `window_linear` | window attention plus a global linear-attention branch added through a gate that starts at 0 | initially identical to `window`; the branch reuses the window attention's projections (`model.linear_share_projections=true`), or gets its own with `false` (about +0.37M parameters) |

```bash
rf3d-train --config configs/brats.yaml --set model.attention=linear                          # global linear attention
rf3d-train --config configs/brats.yaml --set model.attention=window_linear model.linear_stages=[2,3]   # only the deep stages
```

Post-processing at evaluation time (off by default):

```bash
rf3d-evaluate --checkpoint runs/<run>/best.pt --data-root data/BRATS_SPLIT/val_npy --tta \
    --post-island-min 100 --post-et-min 50
```

`--post-island-min N` removes tumour fragments smaller than `N` voxels. `--post-et-min N` relabels the enhancing tumour of
a case as non-enhancing when it has fewer than `N` ET voxels, which avoids a Dice of about 0 on cases with no true ET.
Both numbers are dataset-dependent: choose them on cases that are not used for the final report. When either flag is set
the output lists the results with and without post-processing.

> **Status.** These settings are standard, well-motivated choices, but they have **not** been tuned or benchmarked on
> real BraTS data in this repository. Run `brats.yaml` and `brats_plus.yaml` on the same split and report both.

## Evaluation

```bash
rf3d-evaluate --checkpoint runs/refineformer3d_brats/best.pt \
              --data-root data/BRATS_SPLIT/val_npy --tta --hd95 --out metrics.json
```

Reports Dice and IoU (plus HD95 with `--hd95`) for WT / TC / ET. `--tta` averages 8 flip combinations. HD95 is `nan`
for a case where exactly one of prediction and ground truth is empty, and is averaged with `nanmean`.

## Python API

```python
import torch
from refineformer3d import RefineFormer3D

model = RefineFormer3D(in_channels=4, num_classes=4, ghost=True).eval()
with torch.no_grad():
    logits = model(torch.randn(1, 4, 128, 128, 128))     # [1, 4, 128, 128, 128]
```

## Configuration

| Section | Key | Default | Meaning |
|---|---|---|---|
| `model` | `ghost` | `true` | GhostConv3D (2.94 M) or Conv3D (4.88 M) |
| | `embed_dims` / `depths` / `num_heads` | `[32,96,128,256]` / `[1,1,1,1]` / `[1,2,2,2]` | width, blocks and heads per stage |
| | `window_sizes` | `[[4,4,4],[2,4,4],[2,2,2],[1,2,2]]` | attention window per stage |
| | `deep_supervision` | `false` | train the auxiliary decoder heads |
| `data` | `train_root` / `val_root` | `data/BRATS_SPLIT/{train,val}_npy` | preprocessed folders |
| | `batch_size` / `num_workers` | `4` / `4` | |
| `optim` | `lr` / `weight_decay` / `min_lr` | `2e-4` / `1e-5` / `1e-9` | |
| | `t_max` | `null` | cosine length in epochs (`null` = `train.epochs`) |
| `train` | `epochs` / `amp` / `grad_clip` | `300` / `fp16` / `0` | |
| | `ema_decay` | `0` | weight EMA (0 = off) |
| `model` (optional) | `attention` / `linear_stages` / `linear_share_projections` | `window` / `[0,1,2,3]` / `true` | window, linear or both; see [Improved recipe](#improved-recipe-optional) |
| `model` (optional) | `full_res_path` / `full_res_channels` / `antialias` | `false` / `16` / `false` | see [Improved recipe](#improved-recipe-optional) |
| `augment` (optional) | `spatial_p` / `gamma_p` / `intensity_p` | `0` / `0` / `0` | extra augmentation, off by default |
| `loss` (optional) | `region_dice_weight` | `0` | soft Dice on WT / TC / ET |
| `optim` (optional) | `warmup_epochs` | `0` | linear warm-up |

## Implementation notes

The code is the code that produced the 2.94 M-parameter model. Where the paper's prose differs from it, the
repository follows the code:

- **Decoder fusion.** `CrossFuse` is `concat → 1×1×1 GhostConv → GroupNorm → SiLU → squeeze-excite`; the paper
  describes this stage as windowed cross-attention fusion.
- **Attention.** The paper model uses window attention only. `linear` and `window_linear` are optional additions of this
  repository (off by default).
- **Encoder depth.** One transformer block per stage by default, so the shifted-window path is idle unless you set
  `model.depths=[2,2,2,2]` (numerically identical to the original implementation).
- **"Boundary" loss.** The regulariser is a total-variation smoothness term on the softmax output.
- **Deep supervision** is off by default; the original runs supervised the main head only.
- **Added on top of the paper model.** `full_res_path`, `antialias` and the other options in the
  [improved recipe](#improved-recipe-optional) are additions of this repository, off by default.
- **Schedule.** The original scripts ran many more epochs with `T_max=100`; this repository defaults to 300 epochs
  with a single cosine decay.

## Profiling and fast inference

`rf3d-profile` reports complexity, latency, per-module time, the most expensive operators and the effect of each
inference option on speed and on the predictions:

```bash
rf3d-profile --size 128 --modules 3 --ops 10                       # where do the time and MACs go?
rf3d-profile --checkpoint runs/<run>/best.pt --sweep --json profile.json   # compare all inference configurations
rf3d-profile --precision fp16 --channels-last --fused               # one configuration
rf3d-profile --trace trace.json                                     # Chrome / Perfetto trace
```

`--sweep` runs a ladder of configurations on copies of the model and prints, for each, median / p95 latency, speed-up,
CUDA kernels per pass, peak memory, the largest logit difference to the first row and the share of voxels with the
same predicted class. A configuration that fails (for example a cuDNN algorithm that needs gigabytes of workspace) is
reported and the sweep continues. The same switches are available in Python:

```python
from refineformer3d.inference import prepare_for_inference

fast = prepare_for_inference(model, precision="fp16", channels_last=True, fused_kernels=True)
logits = fast(volume)                      # float32 logits, no gradients
```

| Option | What it does | Needs |
|---|---|---|
| `precision` `fp16` / `bf16` | autocast; weights stay float32, normalisations and softmax stay float32 | |
| `channels_last` | `channels_last_3d` memory layout | |
| `fused_kernels` | Triton kernels: fused **window attention** (scores, relative bias, shift mask, softmax and value product in one kernel, any window size) and fused **GroupNorm + SiLU** (a statistics pass and a normalise-activate pass; deterministic) | CUDA, Triton |
| `cuda_graphs` | replays the whole network as a captured CUDA graph (one per input size) | CUDA |
| `compile` | `torch.compile` (`compile_mode="reduce-overhead"` adds CUDA graphs) | |

Every fused path falls back to the PyTorch reference path when Triton or CUDA is missing, and is only used without
autograd, so training and the checkpoints are unchanged (`GroupNormSiLU` has the same parameter names as `GroupNorm`).
The tests compare each kernel with the PyTorch reference: fp32 agrees to about 1e-6, and in half precision the fused
window attention is at least as close to the fp32 result as PyTorch's own half-precision path (in bf16 on the widest
stage the error against fp32 is 0.007 fused against 0.085 unfused).

**Where the compute goes.** At 128³ the model needs 192.6 GMACs, and **one layer, the 3×3×3 Ghost convolution of the
final ×2 decoder stage, is 68 % of them** (130 GMACs; it runs at the full 128³ resolution on 96 input channels). The
attention is a small share. Making the model substantially cheaper therefore needs an architectural change to that
stage (and retraining); no inference switch can remove those MACs. The fused kernels attack the memory-bound parts
(GroupNorm, window attention) around it.

**What was measured.** On the author's RTX 5080, which was **shared with another job running at ~95 % utilisation**, so
latencies are indicative and should be repeated on an idle GPU. GroupNorm + SiLU on a `48 × 128³` tensor took 1.4 ms
fused against 10.5 ms in PyTorch. For the whole model at 128³ (batch 1): fp32 eager 73 ms, with fused kernels 59 ms
(×1.23, 269 → 233 CUDA kernels). `channels_last` was **slower** (×0.47 in fp32) and fp16 in the default layout failed
with a 10 GiB cuDNN allocation on this GPU, while fp16 with `channels_last` ran; always check the sweep on your own
hardware rather than assuming a switch helps.

## Repository layout

```
refineformer3d/
├── configs/                   brats.yaml · brats_conv.yaml · brats_plus.yaml · smoke.yaml · smoke_plus.yaml
├── src/refineformer3d/
│   ├── models/
│   │   ├── blocks/            drop_path · ghost_conv3d · group_norm_silu · low_rank_linear · mix_ffn3d
│   │   │                      patch_embed3d · transformer_block3d · window_attention3d · linear_attention3d
│   │   │                      blur_pool3d · max_blur_pool3d · full_resolution_stem
│   │   ├── encoder/           hierarchical_encoder3d
│   │   ├── decoder/           cross_fuse · decoder_block3d · refined_decoder_head3d
│   │   ├── functional/        window_partition · window_reverse · attention_mask · padding · …
│   │   ├── refineformer3d.py  factory.py
│   ├── data/
│   │   ├── preprocessing/     nifti_io · intensity · cropping · labels · case_preprocessor · pipeline · splits
│   │   ├── transforms/        random_flip3d · random_rotation3d · random_noise3d · random_spatial3d
│   │   │                      random_gamma3d · random_intensity3d · compose3d · build
│   │   ├── splits/            brats2017_train.csv · brats2017_val.csv
│   │   └── brats_dataset.py   loaders.py · constants.py
│   ├── kernels/               Triton: window_attention · group_norm_silu (availability check, PyTorch fallbacks)
│   ├── inference/             inference_config · inference_model · cuda_graph_runner · prepare
│   ├── profiling/             complexity · latency · memory · module_timing · op_profile · sweep · report
│   ├── losses/                dice · focal_tversky · weighted_cross_entropy · smoothness · region_dice · refineformer_loss
│   ├── metrics/               dice_score · iou_score · hd95 · brats_regions · evaluate_case
│   ├── engine/                trainer · train_epoch · validate · predict · tta · checkpoint · amp · optim · ema
│   ├── config/                typed dataclass configs + YAML loader with CLI overrides
│   ├── postprocess/           suppress_small_enhancing · remove_small_islands · postprocess_prediction
│   ├── utils/                 seed · device · logger · params
│   └── cli/                   preprocess · train · evaluate · profile
├── tests/
├── pyproject.toml · requirements.txt · LICENSE
```

Every class lives in its own module, and each sub-package re-exports its public names through `__init__.py`, e.g.
`from refineformer3d.models.blocks import GhostConv3D`.

## Tests

```bash
pytest
```

The suite covers parameter counts (2.94 M / 4.88 M), forward and backward passes, arbitrary input sizes, every loss
and metric, the augmentations, the complete preprocessing pipeline on synthetic NIfTI volumes, and an end-to-end CPU
run of preprocess → train → resume → evaluate, also with the full improved recipe (EMA, warm-up, extra augmentation,
full-resolution path, post-processing). The fused Triton kernels and CUDA graphs are compared with the PyTorch
reference (those tests run only when a CUDA device and Triton are present), and the profiling tools and CLI are
exercised. No patient data is needed.

## Citation

```bibtex
@article{tyagi2026refineformer3d,
  title   = {RefineFormer3D: Efficient 3D Medical Image Segmentation via Adaptive Multi-Scale Transformer with Cross Attention Fusion},
  author  = {Tyagi, Kavyansh and Rathi, Vishwas and Goyal, Puneet},
  journal = {arXiv preprint arXiv:2602.16320},
  year    = {2026}
}
```

## Acknowledgements

The 411 / 73 case lists and the 128³ centre-crop protocol follow the SegFormer3D BraTS-2017 setup, so that results are
comparable under the same data protocol. No SegFormer3D code is included. BraTS data belongs to its providers and
must be obtained from the official source.

## License

[MIT](LICENSE)
