# Details

## Method

For each training pair (source `x`, target `y`, region of interest `R`):

1. **Linear fit** inside `R`: `(a, b) = argmin Σ_{v∈R} (y_v − a·x_v − b)²`, i.e. `a = Cov_R(x, y) / Var_R(x)`.
2. **Residual**: `e_v = y_v − (a·x_v + b)`. A positive residual means the target is brighter than the linear prediction.
3. **Weighted region**: `M = { v ∈ R : e_v ≥ P98(e | R) and e_v > 0 }`, at most 2 % of `R`.
4. **Loss**: `w_v = 1 + λ·1[v ∈ M]` with `λ = 4`, and

```
L_W = Σ_v w_v (ŷ_v − y_v)² / Σ_v w_v          (sums over the whole padded volume)
```

Training uses L2 (`λ = 0`) for the first third of the steps and `L_W` for the rest; the second stage continues from the
complete state of the first (weights, EMA, optimiser, step counter). `M` is computed offline for training cases only and
is never used at inference. In the code the slope and the residual are called `k` and `r` (`enh_mask` in `w4.py`).

Because `M` depends on the target, the weighted loss does not estimate the conditional mean. Its voxel-wise optimum is
`E[y|x] + λ·Cov(m, y | x) / (1 + λ·P(m = 1 | x))`, which is never below the conditional mean: weighting pushes uncertain
voxels towards the brighter outcome. It therefore lowers the error in the weighted region and slightly raises the
unweighted global error, which is what the weighting ablation in [RESULTS.md](RESULTS.md) shows.

### Shared settings (`w4lib/config.py`)
- **Network:** Med-DDPM 3D U-Net with 5 levels (64, 64, 128, 192, 256 channels), one residual block per encoder
  level and two per decoder level, and self-attention only in the bottleneck. 39.8M parameters.
- **Training:** whole volumes padded to a multiple of 16, batch size 1. Adam at lr 1e-4 with a 1k-step warm-up and
  optional cosine decay, gradient clipping at 1, EMA 0.999, bf16 autocast.
- **Checkpoints:** `latest.pt` is written at every evaluation. `best.pt` is the checkpoint with the lowest unweighted
  validation MSE. Predictions use `latest.pt` by default, and so do the results in the paper: the final checkpoint after
  a fixed number of steps, not one chosen on the validation set. `best.pt` is kept for reference only.

### What differs per task (`configs/*.yaml`)
| | ct | flair | t1ce |
|---|---|---|---|
| region `R` for `M` | body mask | head mask | brain mask after 5 binary dilations (6-connected) |
| L2 → W4 steps | 20k → 60k | 5k → 15k | 40k → 120k |
| W4 cosine decay | 50k–60k | 12k–15k | 100k–120k |

## Scope
- **Included:** preprocessing of SynthRAD2023 brain and WMH (`prep/synthrad.py`, `prep/wmh.py`), the weighted region
  `M`, training and inference, with the configurations of three of the seven test sets (`ct` = SynthRAD2023 brain,
  `flair` = WMH, `t1ce` = NTUH).
- **Not included:** the evaluation scripts that compute the metrics in the paper's tables; the preprocessing and
  configurations of SynthRAD2023 pelvis and SynthRAD2025 (their schedule is given under *Not included* in the README); the
  ablation variants B, C and D; the baselines (Med-DDPM, VolDiT, JiR); and the preprocessing of the
  in-house T1CE data (registration, brain-mask extraction, intensity normalisation; the images are not skull-stripped). `prep/ntuh_cache.py` starts from images
  that are already registered and normalised. The MAE written to `curve.csv` during training is a monitoring value. It
  is not the metric reported in the paper.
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
