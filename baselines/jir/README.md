# JiR baseline

The code that trained the released JiR checkpoints (`<ds>_JiR.ckpt`, see [Pretrained checkpoints](../../README.md#pretrained-checkpoints))
and wrote the JiR predictions scored in the paper.

- Upstream: [siyuan-mei/JiR](https://github.com/siyuan-mei/JiR), commit `943cb5555157823cdb98a24b211d13937ecd2ad6`
  ("Prepare JiR for public release"). MIT License, Copyright (c) 2026 Siyuan Mei; the notice is in the upstream
  `LICENSE` and stays with the patched code.
- Paper: Mei et al., *Time Matters: Rethinking Diffusion and Flow Models in One-Step Medical Image Translation*, MICCAI 2026.

## Files

| File | Purpose |
|---|---|
| `jir.patch` | Changes to the upstream repository (apply with `git apply`). |
| `jir_cache.py` | Builds the training cache from `<root>/prep/{train,val}/{src,tgt}`. |
| `configs/native/<ds>.yaml` | Training and inference config per data set. |
| `predict_jir.py` | Inference: `<root>/prep/<split>/src` → `<out_dir>/<case>.npy`, ready for `evaluation/`. |

## Changes to upstream

`jir.patch` changes three files:

1. **`data/dataset/npycache.py`** (new). Paired dataset that reads the cache written by `jir_cache.py`. The upstream
   loaders re-scale each volume by its own min/max. That step is skipped here, so the target keeps a fixed scale (CT in
   HU, FLAIR in P95 units) and predictions map back linearly. Augmentation is the upstream `RandFlipd(spatial_axis=2, prob=0.5)`.
2. **`main.py`**. Adds the datasets `sr23brain`, `sr23pelvis`, `sr25` and `wmh`. Each one uses `NpyCacheDataset` with
   the `train` split for training and the `val` split for validation.
3. **`models/nets/cond_unet.py`**. Optional gradient checkpointing (`net.use_checkpoint`, default off) of the encoder and
   decoder blocks during training. It saves memory and does not change the computation. Inference is unaffected.

The network, loss, flow and sampler are unchanged. The configs use the upstream JiR recipe: CondUNet with 6 stages, BiF
flow, x-prediction, time consistency with λ_t = 0.5, t ~ U(0, 1), Adam with constant lr 2e-4, and one sampling step.
The differences from upstream are:

- Input: the W4 per-case body crop with no resampling. Each axis is centre-padded to a multiple of 32 with background.
- Batch size 1.
- Number of epochs set to match the W4 step budget.

| Data set | Train / val cases | Epochs (steps) | Validation every | Selected epoch | Released file |
|---|---|---|---|---|---|
| SynthRAD2023 brain | 144 / 18 | 417 (60,048) | 40 epochs | 400 | `sr23brain_JiR.ckpt` |
| SynthRAD2023 pelvis | 144 / 18 | 104 (14,976) | 10 epochs | 100 | `sr23pelvis_JiR.ckpt` |
| SynthRAD2025 | 411 / 50 | 37 (15,207) | 4 epochs | 20 | `sr25_JiR.ckpt` |
| MICCAI WMH 2017 | 54 / 6 | 278 (15,012) | 28 epochs | 224 | `wmh_JiR.ckpt` |

## Installation

```bash
git clone https://github.com/siyuan-mei/JiR.git && cd JiR
git checkout 943cb5555157823cdb98a24b211d13937ecd2ad6
git apply /path/to/W4/baselines/jir/jir.patch
cp -r /path/to/W4/baselines/jir/configs/native configs/          # needed for training (main.py reads configs/)
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install "numpy<2" scipy scikit-learn omegaconf==2.3.0 SimpleITK==2.5.0 monai==1.4.0 timm==1.0.15 lpips \
    lightning lightning-utilities==0.14.3 wandb tqdm "matplotlib<3.9" nibabel
```

Environment used for the paper: Python 3.12, PyTorch 2.11.0 (CUDA 12.8), MONAI 1.4.0, Lightning 2.6.6, NumPy 1.26.4.

## Data

Run the W4 preprocessing first (`prep/synthrad.py`, `prep/wmh.py`; see [Data](../../README.md#data)). Both scripts and
`jir_cache.py` read `<root>/prep/<split>/{src,tgt}`. In the commands below, `DATA` is the corresponding root
(`data_ct`, `data_pelvis`, `data_sr25` or `data_flair`) and `ds` is `sr23brain`, `sr23pelvis`, `sr25` or `wmh`.

## Training

```bash
cd JiR
python /path/to/W4/baselines/jir/jir_cache.py --root /path/to/DATA --out /path/to/jir_cache/<ds>
DATA_ROOT=/path/to/jir_cache/<ds> WANDB_MODE=offline python main.py --config_path native/<ds> --run_name native_<ds>
```

Checkpoints are written to `work_dir/<ds>/native_<ds>/checkpoints/`. After every validation round (see the table above),
the upstream `CheckpointCallback` computes the mean MSE over all validation cases. This uses the same one-step sampler as
inference and is computed on the [0, 1] scale over the padded volume. When the MSE improves on the best value so far,
the callback overwrites `best_mse_epoch<N>.ckpt`. That file holds the model weights only and is the released checkpoint. The
callback also keeps `best_psnr_*`, `best_ssim_*` and the latest `epoch_*.ckpt`, which were not used.

Peak GPU memory with batch size 1 and gradient checkpointing: about 74 GB (SynthRAD2023 brain, A100 80 GB),
129 GB (pelvis, H200), 122 GB (SynthRAD2025, H200) and 16 GB (WMH, A100). The brain and WMH models were trained with
`train_cfg.num_workers: 0` (a data-loading setting only). Training is not bit-reproducible: cuDNN kernels are
non-deterministic, and the data-loader setting changes the order of the random flips.

## Inference

```bash
python /path/to/W4/baselines/jir/predict_jir.py --jir /path/to/JiR \
    --cfg /path/to/W4/baselines/jir/configs/native/<ds>.yaml --ckpt /path/to/<ds>_JiR.ckpt \
    --root /path/to/DATA --split test --out_dir /path/to/pred/jir
```

- Each test case is padded the same way as in `jir_cache.py` and translated in one deterministic step (no noise for the
  BiF flow).
- The padding is then cropped off. Each case is saved as float16 in [-1, 1] on the `prep/<split>/tgt` crop grid.
- Score the folder with `evaluation/` like the other methods (`--pred_dir /path/to/pred/jir`).
- `--check_valstep` compares the first case with the upstream `DiffusionModel.validation_step` output.
- Inference needs one GPU. A SynthRAD2023 brain volume takes about 0.1 s and 13 GB on an H200.

## Reproducibility check

We cloned the upstream commit, applied `jir.patch` and ran `predict_jir.py` with the released checkpoints on test and
validation cases of all four data sets. The outputs are bit-identical to the predictions scored in the paper, and the
inputs built by `jir_cache.py` are bit-identical to the training cache of the released models.
