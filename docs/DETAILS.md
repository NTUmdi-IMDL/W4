# Details

## Method

The method is described in the paper and, step by step, in the module docstring and comments of `w4.py`. In the code the
slope and the residual of the linear fit are called `k` and `r` (`enh_mask`), and the weighted region `M` is the
"enhancement mask".

## Settings (`w4lib/config.py`)
- **Network:** Med-DDPM 3D U-Net with 5 levels (64, 64, 128, 192, 256 channels), one residual block per encoder
  level and two per decoder level, and self-attention only in the bottleneck. 39.8M parameters.
- **Training:** whole volumes padded to a multiple of 16, batch size 1. Adam at lr 1e-4 with a 1k-step warm-up and
  optional cosine decay, gradient clipping at 1, EMA 0.999, bf16 autocast.
- **Checkpoints:** `latest.pt` is written at every evaluation. `best.pt` is the checkpoint with the lowest unweighted
  validation MSE. Predictions use `latest.pt` by default, and so do the results in the paper: the final checkpoint after
  a fixed number of steps, not one chosen on the validation set. `best.pt` is kept for reference only.

Everything that differs between the tasks (region `R`, number of steps, cosine decay) is in `configs/<task>.yaml`.

## Reproducibility notes
- The MAE written to `curve.csv` during training is a monitoring value. It is not the metric reported in the paper.
- `prep/ntuh_cache.py` starts from NTUH images that are already registered and normalised (registration, brain-mask
  extraction, intensity normalisation; the images are not skull-stripped).
- **Expect close results, not identical ones.** The forward pass runs in bf16 autocast and cuDNN kernels are not
  deterministic, so even with a fixed seed (`ct` and `flair`: `seed: 42`) a rerun is not bit-identical; the `t1ce` runs
  used no fixed seed (`seed: null`). A rerun therefore matches the reported numbers only within a small tolerance.
- **T1CE input precision:** the reported T1CE models were trained on inputs cached as float16. The reported T1CE
  predictions were made from float32 inputs (`prep/ntuh_cache.py --dtype float32`, `prep/ntuh.py --dtype float32`).

## Data layout (`w4lib/data.py`)
```
<root>/splits/split.csv                columns: case, split (train / val / test)
<root>/prep/<split>/{src,tgt,mask}/    <case>.npy, (x, y, z); images float16 (or float32) in [-1, 1]; mask uint8.
                                       SynthRAD and WMH volumes are -1 outside the mask; NTUH volumes are not masked
<root>/unified/aux/train/enh/          mask M                      (written by w4.py mask)  
<root>/unified/aux/<split>/w4/         predictions                 (written by w4.py predict)
<root>/unified/runs/{l2,w4}/           checkpoints, curve.csv, run.json
```

## Tests
- `python tests/test_local.py` (no GPU, no data): the mask against a reference implementation, data loading (axis order,
  padding), the schedules in the configs, and the safety checks below.
- `python tests/test_pipeline.py`: checkpoint saving and resuming on the CPU; with a GPU also the full pipeline
  (mask -> L2 -> W4 -> predict) on a tiny random data set.

## Safety checks
- `w4.py mask` records its settings in `aux/train/enh/params.json`. It stops if existing masks were made with other
  settings or differ from the current rule, so `enh_qc.csv` always describes the masks that training reads.
- `w4.py predict` records in `source.json` of each prediction folder the checkpoint (path, SHA-256, step) and every case
  it has written, updated after each case. Only those cases are reused; all others are recomputed, so an interrupted
  `--overwrite` never leaves older predictions behind as new ones. Another checkpoint is refused without `--overwrite`.
- `w4.py train --stage w4` checks the masks before training: they must exist for every training case and have been made
  with the current settings (`params.json`), so the checkpoint never records one setting while training with another.
- Each operation checks only the folders it reads (inference: the source images of the requested splits) and stops with
  the folder names it finds when `src` / `tgt` / `mask` / `split_csv` do not match the data.
- Training stops before it starts if there are no training or no validation cases (except `--overfit`, which validates on
  training cases), and if `sel_csv` is missing, repeats a case or lists a case outside the validation split.
- The W4 stage copies the L2 state to `latest.pt` through a temporary file, so an interrupted copy leaves no partial file.
