<div align="center">

# RefineFormer3D

**Lightweight hierarchical transformer for 3D medical image segmentation**

[![arXiv](https://img.shields.io/badge/arXiv-2602.16320-b31b1b.svg)](https://arxiv.org/abs/2602.16320)
![Python](https://img.shields.io/badge/python-3.9%2B-3776AB.svg?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C.svg?logo=pytorch&logoColor=white)
![Params](https://img.shields.io/badge/params-2.94M-success.svg)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Shifted-window 3D attention · GhostConv3D · low-rank Mix-FFN · refined multi-scale decoder

</div>

---

> **RefineFormer3D: Efficient 3D Medical Image Segmentation via Adaptive Multi-Scale Transformer with Cross Attention Fusion**
> Kavyansh Tyagi, Vishwas Rathi, Puneet Goyal. *arXiv:2602.16320*, 2026.

RefineFormer3D segments brain-tumour MRI (BraTS) with only **2.94 M parameters** (4.88 M with plain Conv3D).
This repository holds the model, the BraTS preprocessing pipeline, and the training and evaluation code.
No data and no trained weights are included.

## Contents

[Architecture](#architecture) · [Results](#results) · [Installation](#installation) · [Data](#data-preparation) ·
[Training](#training) · [Evaluation](#evaluation) · [Python API](#python-api) · [Configuration](#configuration) ·
[Implementation notes](#implementation-notes) · [Layout](#repository-layout) · [Tests](#tests) · [Citation](#citation)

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
| `TransformerBlock3D` | pre-norm shifted-window self-attention with 3D relative position bias, followed by `MixFFN3D` |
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
git clone https://github.com/<your-username>/refineformer3d.git
cd refineformer3d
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

## Implementation notes

The code is the code that produced the 2.94 M-parameter model. Where the paper's prose differs from it, the
repository follows the code:

- **Decoder fusion.** `CrossFuse` is `concat → 1×1×1 GhostConv → GroupNorm → SiLU → squeeze-excite`; the paper
  describes this stage as windowed cross-attention fusion.
- **Encoder depth.** One transformer block per stage by default, so the shifted-window path is idle unless you set
  `model.depths=[2,2,2,2]` (numerically identical to the original implementation).
- **"Boundary" loss.** The regulariser is a total-variation smoothness term on the softmax output.
- **Deep supervision** is off by default; the original runs supervised the main head only.
- **Schedule.** The original scripts ran many more epochs with `T_max=100`; this repository defaults to 300 epochs
  with a single cosine decay.

## Repository layout

```
refineformer3d/
├── configs/                   brats.yaml · brats_conv.yaml · smoke.yaml
├── src/refineformer3d/
│   ├── models/
│   │   ├── blocks/            drop_path · ghost_conv3d · low_rank_linear · mix_ffn3d
│   │   │                      patch_embed3d · transformer_block3d · window_attention3d
│   │   ├── encoder/           hierarchical_encoder3d
│   │   ├── decoder/           cross_fuse · decoder_block3d · refined_decoder_head3d
│   │   ├── functional/        window_partition · window_reverse · attention_mask · padding · …
│   │   ├── refineformer3d.py  factory.py
│   ├── data/
│   │   ├── preprocessing/     nifti_io · intensity · cropping · labels · case_preprocessor · pipeline · splits
│   │   ├── transforms/        random_flip3d · random_rotation3d · random_noise3d · compose3d · build
│   │   ├── splits/            brats2017_train.csv · brats2017_val.csv
│   │   └── brats_dataset.py   loaders.py · constants.py
│   ├── losses/                dice · focal_tversky · weighted_cross_entropy · smoothness · refineformer_loss
│   ├── metrics/               dice_score · iou_score · hd95 · brats_regions · evaluate_case
│   ├── engine/                trainer · train_epoch · validate · predict · tta · checkpoint · amp · optim
│   ├── config/                typed dataclass configs + YAML loader with CLI overrides
│   ├── utils/                 seed · device · logger · params
│   └── cli/                   preprocess · train · evaluate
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
run of preprocess → train → resume → evaluate. No patient data is needed.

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
