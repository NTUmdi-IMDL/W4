# VolDiT baseline

The VolDiT code used for the paper's results, as a patch against the official implementation
([Cardio-AI/voldit](https://github.com/Cardio-AI/voldit), commit `76c7063`, Apache-2.0) plus the scripts and configs
of our runs. It trains and samples the released `<ds>_VolDiT_ae.pth` / `<ds>_VolDiT_dit.pth` checkpoints
(`ds` = `sr23brain`, `sr23pelvis`, `sr25`, `wmh`).

## Changes to VolDiT

Adapted to paired image-to-image translation (Appendix B of the paper):

- **CT-specific intensity handling removed.** No HU clipping, rescaling or resizing to 512 x 512 x 256; the
  images come from `prep/*.py` in [-1, 1] and are padded (centred, background -1) to a fixed canvas per data set.
- **16-channel KL autoencoder** (`AutoencoderKL`) instead of the VQ-GAN: the same encoder and decoder, with a
  diagonal Gaussian posterior (KL weight 1e-6); latents are the posterior mean, at 1/8 of the canvas size. One
  autoencoder is trained on source and target images.
- **Source conditioning:** the encoded source image, scaled by the latent scale factor, is concatenated to the
  noisy target latent at the DiT input (`cond_channels: 16`).
- **Endpoint fine-tuning:** after DiT training (v-prediction, 300-step cosine schedule), only the final time step is
  trained further (`finetune_endpoint.py`): from pure noise, the one-step estimate
  x0 = sqrt(abar_T) eps - sqrt(1 - abar_T) v is regressed to the target latent (MSE). Inference is this single step.

Latent scale factors (1 / std of the training-set target latents):

| Data set | Canvas (x, y, z) | Latent | Scale factor |
|---|---|---|---|
| SynthRAD2023 brain (`sr23brain`) | 288 x 288 x 272 | 36 x 36 x 34 | 5.018295 |
| SynthRAD2023 pelvis (`sr23pelvis`) | 576 x 384 x 160 | 72 x 48 x 20 | 4.134309 |
| SynthRAD2025 (`sr25`) | 560 x 464 x 160 | 70 x 58 x 20 | 5.183186 |
| MICCAI WMH 2017 (`wmh`) | 256 x 256 x 112 | 32 x 32 x 14 | 4.197391 |

`voldit.patch` turns `src/` of upstream commit `76c7063` (the commit our work started from) into exactly the tree that
trained and sampled the released checkpoints. [`NOTICE`](NOTICE) lists the changed files. Some options in the patched code (pixel-space mode, residual targets, loss-weight maps,
TGCA switches) come from other experiments and are not used here.

## Installation

```bash
git clone https://github.com/Cardio-AI/voldit.git && cd voldit
git checkout 76c7063
git apply /path/to/W4/baselines/voldit/voldit.patch
export VOLDIT_DIR=$PWD
```

Tested with Python 3.11/3.12, torch 2.4.1 (CUDA 12.1), MONAI 1.4.0, omegaconf 2.3, nibabel 5, pandas, lpips 0.1.4
and tensorboard. Please use torch 2.4 as listed. `pip install -e .`
in the VolDiT folder asks for MONAI >= 1.5; install the packages above instead.

## Data

The standard layout of this repository (`prep/*.py`): `<root>/prep/<split>/{src,tgt,mask,meta}`. Predictions are
written as `<case>.npy` on the crop grid, so [`evaluation/`](../../evaluation) can score them like W4 outputs.

## Inference with the released checkpoints

```bash
cd baselines/voldit
python predict.py --dataset sr23brain --root /path/to/data_ct \
    --ae sr23brain_VolDiT_ae.pth --dit sr23brain_VolDiT_dit.pth --split test
# -> /path/to/data_ct/unified/aux/test/voldit/<case>.npy
python predict.py --dataset sr23pelvis --root /path/to/data_ct_pelvis --ae sr23pelvis_VolDiT_ae.pth --dit sr23pelvis_VolDiT_dit.pth --split test
python predict.py --dataset sr25       --root /path/to/data_ct_sr25   --ae sr25_VolDiT_ae.pth       --dit sr25_VolDiT_dit.pth       --split test
python predict.py --dataset wmh        --root /path/to/data_flair     --ae wmh_VolDiT_ae.pth        --dit wmh_VolDiT_dit.pth        --split test
```

The paper used seed 42 and fp16 autocast for the DiT step and the decoder (the defaults). The noise of each case
comes from one `torch.manual_seed(seed)` and the split's sorted case order (`--case` keeps that order). CUDA random
numbers depend on the GPU model, so the noise, and with it the predictions, match ours exactly only on the same GPU
model (RTX 4090 for the SynthRAD sets, H200 for WMH). On other GPUs the voxel differences are as large as those between
two seeds, and the metrics are the same.

## Training

```bash
VOLDIT_DIR=/path/to/patched/voldit bash train.sh <sr23brain|sr23pelvis|sr25|wmh> /path/to/data_root /path/to/work_dir
```

`train.sh` runs all steps of our runs on one GPU:

1. `prepare.py`: pads every source and target crop to the canvas and writes NIfTI + id lists (the upstream scripts read
   NIfTI through MONAI).
2. Autoencoder: `src/scripts/train_vqgan.py` with `configs/<ds>_ae.yaml` (96^3 random crops, batch 4).
3. Latents of all splits: `src/scripts/encode_images.py` (posterior mean, fp32).
4. Scale factor: `src/scripts/compute_scale_factor.py` on the training target latents, written into a copy of
   `configs/<ds>_dit.yaml`.
5. DiT: `src/scripts/train_dit.py` (batch 4, lr 1e-4 with x0.999 per epoch, EMA 0.999, seed 42).
6. Endpoint fine-tuning: `finetune_endpoint.py` from the last DiT epoch, seed 42.

| Data set | Autoencoder epochs | DiT epochs (start of fine-tuning) | Fine-tuning updates | Released files |
|---|---|---|---|---|
| `sr23brain` | 2044 | 2050 (epoch 2049) | 30,000 | `ae/final_model.pth`, `ft_B/ft_30000.pth` |
| `sr23pelvis` | 134 | 1030 (epoch 1029) | 15,000 | `ae/final_model.pth`, `ft_B/ft_15000.pth` |
| `sr25` | 47 | 360 (epoch 359) | 15,000 | `ae/final_model.pth`, `ft_B/ft_15000.pth` |
| `wmh` | 360 | 2650 (epoch 2649) | 15,000 | `ae/final_model.pth`, `ft_B/ft_15000.pth` |

`ae/final_model.pth` is `<ds>_VolDiT_ae.pth` and `ft_B/ft_<updates>.pth` is `<ds>_VolDiT_dit.pth`. GPU kernels are not deterministic, so retraining gives similar but
not identical weights.

## Reproducibility check

We applied `voldit.patch` to a fresh clone at `76c7063` and ran `predict.py` with the released checkpoints. On the GPU
model of the paper run, the outputs are identical voxel by voxel to the predictions scored in the paper (WMH, all 116
validation and test cases). On another GPU model, the test MAE of SynthRAD2023 brain, pelvis and SynthRAD2025 agrees
with the paper within 0.4 HU.

## Licence and attribution

VolDiT is by Seyfarth et al. ([paper](https://doi.org/10.1007/978-3-032-38189-7_57),
[code](https://github.com/Cardio-AI/voldit)) and is licensed under the Apache License 2.0 ([`LICENSE-VolDiT`](LICENSE-VolDiT)).
`voldit.patch` changes that code and is distributed under the same licence. [`NOTICE`](NOTICE) lists the changes. The
other files in this folder are by the W4 authors. Please cite VolDiT when you use this baseline.
