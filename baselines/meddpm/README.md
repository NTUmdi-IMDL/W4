# Med-DDPM baseline

The Med-DDPM baseline of the paper, adapted from [Med-DDPM](https://github.com/mobaidoctor/med-ddpm)
(Dorjsembe et al., IEEE JBHI 2024) to paired image translation on our data layout. This is the code that trained the
released checkpoints `*_MedDDPM.pt` and produced the Med-DDPM predictions scored in the paper.

## Changes from upstream Med-DDPM

- **Network.** Med-DDPM's 3D U-Net from [`meddpm/`](../../meddpm) at the repository root (the same code W4 uses; this
  folder imports it, it does not copy it). Base 64 channels, `channel_mult` 1,1,2,3,4, one residual block per encoder level and two per decoder level,
  attention only in the bottleneck. Input = noisy target and source image (2 channels), output = predicted noise.
  39.8M parameters.
- **Diffusion.** Med-DDPM's `GaussianDiffusion` (conditional mode), reduced to the parts that are used
  ([`meddpm_core.py`](meddpm_core.py)). The numerics are unchanged: cosine schedule, T = 250, L1 loss on the noise.
- **Data.** Paired source / target volumes from `prep/*.py` instead of Med-DDPM's NIfTI loader and its fixed image size.
  Each case is used at its own crop size, padded at the end of every axis to a multiple of 16.
- **Training** ([`train.py`](train.py)). Adam (lr 1e-5), batch 1, bf16 autocast, EMA 0.998 updated every 10 steps
  (copied from the model before step 2000), seed 42. Optional random crops (`--patch`).
- **Sampling** ([`sample.py`](sample.py)). Sampling does not start from pure noise. It starts at t* = 225 from
  x_225 = q_sample(iso(source), 225), where iso is a monotone source-to-target intensity map fitted on the training cases
  ([`fit_iso.py`](fit_iso.py)). Then it runs 226 ancestral DDPM steps with the EMA weights, in FP32 (no autocast, TF32 off).
  For WMH, the start image is set to -1 outside the head mask (`--bg_fix`).

## Installation

The requirements of the repository (`pip install -r requirements.txt`) and a CUDA GPU.

## Settings per data set

| Data set | Checkpoint | Isotonic map | Training | Sampling |
|---|---|---|---|---|
| SynthRAD2023 brain | `sr23brain_MedDDPM.pt` | [`iso/sr23brain.json`](iso/sr23brain.json) | 100k steps, full volumes, `--save_every 5000` | t* = 225, FP32 |
| SynthRAD2023 pelvis | `sr23pelvis_MedDDPM.pt` | [`iso/sr23pelvis.json`](iso/sr23pelvis.json) | 50k steps, `--patch 256,256,96`, `--save_every 2500 --log_every 250` | t* = 225, FP32 |
| SynthRAD2025 | `sr25_MedDDPM.pt` | [`iso/sr25.json`](iso/sr25.json) | 50k steps, `--patch 256,256,96`, `--save_every 2500 --log_every 250` | t* = 225, FP32 |
| WMH | `wmh_MedDDPM.pt` | [`iso/wmh.json`](iso/wmh.json) | 50k steps, full volumes, `--save_every 2500 --log_every 250` | t* = 225, FP32, `--bg_fix` |

All runs use the defaults lr 1e-5, batch 1, seed 42, no gradient checkpointing. Only `--steps` and `--patch` change
the trained model; `--save_every` and `--log_every` change only the logging. The `--patch` sizes apply to the tensor axes
(z, x, y), not to the (x, y, z) axes of the prep arrays. The setting `256,256,96` therefore crops x to 256 and y to 96
voxels, and z to 256 (which leaves every pelvis and SynthRAD2025 crop unchanged along z).

Resources of the paper runs:

| Data set | Training: GPU, peak memory, time | Sampling: GPU, peak memory, time per case |
|---|---|---|
| SynthRAD2023 brain | H200, 120 GiB, 26 h | RTX 5090, 22 GiB, about 8 min |
| SynthRAD2023 pelvis | A100 80 GB, 26 GiB, 6.5 h | A100 80 GB, 45 GiB, about 26 min |
| SynthRAD2025 | A100 80 GB, 26 GiB, 5.3 h | A100 80 GB, 39 GiB, about 19 min |
| WMH | H200, 24 GiB, 12.3 h | H200, 6 GiB, about 2–6 min |

Training full brain volumes needs about 120 GiB without gradient checkpointing. `--use_checkpoint` lowers this with the
same maths, but it is slower and was not used for the paper.

## Commands

`<root>` is a data root written by `prep/synthrad.py` or `prep/wmh.py` (`<root>/prep/<split>/{src,tgt,mask}`).

**Isotonic map.** The four maps used in the paper are in [`iso/`](iso). `fit_iso.py` recomputes them from the training
cases. It is deterministic (seed 42).

```bash
python baselines/meddpm/fit_iso.py --root <root> --out baselines/meddpm/iso/sr23brain.json
```

**Training.**

```bash
python baselines/meddpm/train.py --root <brain_root>  --results runs/meddpm_sr23brain  --steps 100000 --save_every 5000
python baselines/meddpm/train.py --root <pelvis_root> --results runs/meddpm_sr23pelvis --steps 50000 --save_every 2500 --log_every 250 --patch 256,256,96
python baselines/meddpm/train.py --root <sr25_root>   --results runs/meddpm_sr25       --steps 50000 --save_every 2500 --log_every 250 --patch 256,256,96
python baselines/meddpm/train.py --root <wmh_root>    --results runs/meddpm_wmh        --steps 50000 --save_every 2500 --log_every 250
```

The final checkpoint is `<results>/model-final.pt`. The released `*_MedDDPM.pt` files are these files, renamed.

**Inference with the released checkpoints.** The commands write `<out>/<case>.npy` (crop grid, [-1, 1]) for
[`evaluation/`](../../evaluation).

```bash
python baselines/meddpm/sample.py --root <brain_root>  --ckpt sr23brain_MedDDPM.pt  --iso baselines/meddpm/iso/sr23brain.json  --split test --out pred/sr23brain_meddpm
python baselines/meddpm/sample.py --root <pelvis_root> --ckpt sr23pelvis_MedDDPM.pt --iso baselines/meddpm/iso/sr23pelvis.json --split test --out pred/sr23pelvis_meddpm
python baselines/meddpm/sample.py --root <sr25_root>   --ckpt sr25_MedDDPM.pt       --iso baselines/meddpm/iso/sr25.json       --split test --out pred/sr25_meddpm
python baselines/meddpm/sample.py --root <wmh_root>    --ckpt wmh_MedDDPM.pt        --iso baselines/meddpm/iso/wmh.json        --split test --out pred/wmh_meddpm --bg_fix
```

**Random seed.** Sampling is stochastic. Each run seeds the generator once (`--seed 42`) and then samples the cases of
the split in sorted order, so the noise of a case depends on the cases before it.
`--cases A,B` samples only the listed cases. It still advances the generator over the skipped cases (same draws, no
network), so the listed cases get the same noise as in a full run.

The paper predictions were made with PyTorch 2.11 (CUDA 12.8) on the GPUs in the sampling column above. On the same GPU
model, these commands reproduce them bit for bit. On another GPU model, the last-bit differences grow over the 226
stochastic steps into a different sample of similar quality.

## Reproducibility check

With the released checkpoints and the maps in [`iso/`](iso), `sample.py` reproduces the predictions scored in the paper
bit for bit on the GPU model of the paper run, for all four data sets. `fit_iso.py` recomputes the four maps
identically.

## License

GPL-3.0, like Med-DDPM and the rest of this repository (see [`LICENSE`](../../LICENSE)). The diffusion code in
`meddpm_core.py` comes from Med-DDPM's `diffusion_model/trainer.py`, which is based on
[denoising-diffusion-pytorch](https://github.com/lucidrains/denoising-diffusion-pytorch) (MIT License, Copyright (c)
2020 Phil Wang; notice in [`meddpm/LICENSE-denoising-diffusion-pytorch`](../../meddpm/LICENSE-denoising-diffusion-pytorch)).
The changes are listed at the top of `meddpm_core.py`. The U-Net and its notices are in [`meddpm/`](../../meddpm)
(see `meddpm/NOTICE`).
