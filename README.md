# W4: Region-Weighted Full-Volume 3D Regression for Medical Image Translation

Code for "Region-Weighted Full-Volume 3D Regression for Medical Image Translation Across Contrast, Modality, and
Sequence" (Shao-Yang Hung, Chia Hsuan Chang, Zolnamar Dorjsembe, Furen Xiao), under review at MIDL 2027.

W4 is a 3D U-Net trained by direct regression. It predicts the whole target volume in one forward pass, and its loss
gives more weight to the voxels that a linear intensity mapping of the source image cannot explain. We use it for
T1W → T1CE, MRI → CT and T1W → FLAIR.

<p align="center"><img src="assets/fig1_overview.png" alt="Overview of W4" width="92%"></p>

## Synthetic samples

Sagittal, coronal and axial views of one test volume per task. These are the test cases with the lowest W4 error in each
data set; the comparison with the baselines under [Results](#results) uses the median case of each task.

**MRI → CT** (SynthRAD2023 brain)

<table>
  <tr><th align="center">Input MRI</th><th align="center">Real CT</th></tr>
  <tr><td><img src="assets/demo/mr2ct_input.gif" alt="input" width="100%"></td><td><img src="assets/demo/mr2ct_real.gif" alt="real" width="100%"></td></tr>
  <tr><th align="center">W4 (synthetic CT)</th><th align="center">Absolute error (0–400 HU)</th></tr>
  <tr><td><img src="assets/demo/mr2ct_w4.gif" alt="w4" width="100%"></td><td><img src="assets/demo/mr2ct_error.gif" alt="error" width="100%"></td></tr>
</table>

**T1W → T1CE** (NTUH, shown inside the brain mask)

<table>
  <tr><th align="center">Input T1W</th><th align="center">Real T1CE</th></tr>
  <tr><td><img src="assets/demo/t1w2t1ce_input.gif" alt="input" width="100%"></td><td><img src="assets/demo/t1w2t1ce_real.gif" alt="real" width="100%"></td></tr>
  <tr><th align="center">W4 (synthetic T1CE)</th><th align="center">Absolute error</th></tr>
  <tr><td><img src="assets/demo/t1w2t1ce_w4.gif" alt="w4" width="100%"></td><td><img src="assets/demo/t1w2t1ce_error.gif" alt="error" width="100%"></td></tr>
</table>

## Results

PSNR (dB) on the test sets, higher is better.

| Test set (cases) | Med-DDPM | VolDiT | JiR | W4 |
|---|---|---|---|---|
| NTUH T1W → T1CE (244) | 25.08 | 24.00 | 24.01 | **27.18** |
| SynthRAD2023 brain MRI → CT (18) | 25.59 | 23.96 | 26.78 | **27.34** |
| SynthRAD2023 pelvis MRI → CT (18) | 24.89 | 22.48 | 26.34 | **28.80** |
| SynthRAD2025 head and neck MRI → CT (16) | 21.80 | 21.53 | 21.97 | **24.38** |
| SynthRAD2025 thorax MRI → CT (18) | 23.36 | 23.69 | 24.45 | **25.87** |
| SynthRAD2025 abdomen MRI → CT (18) | 22.86 | 23.27 | 24.14 | **25.51** |
| WMH T1W → FLAIR (110) | 25.53 | 23.17 | 22.93 | **27.08** |

Segmentation Dice when the synthetic images are used on their own, higher is better.

| Downstream task | Med-DDPM | VolDiT | JiR | W4 | Real images |
|---|---|---|---|---|---|
| White matter lesions segmented on synthetic FLAIR | 0.357 | 0.029 | 0.002 | **0.513** | 0.793 |
| Tumour segmentation trained on synthetic T1CE | 0.087 | 0.269 | 0.379 | **0.540** | 0.645 |

Numbers are test-set means from the paper. The three baselines were retrained on the same splits and scored with the
same code. W4 shares its 39.8M-parameter network with Med-DDPM and takes 0.59 s per WMH volume (Med-DDPM: 137.8 s).

<details>
<summary>Comparison with the baselines on the median test case of each task</summary>
<br>
<p align="center"><img src="assets/fig2_qualitative.png" alt="Median test case per task" width="62%"></p>

Columns: input, Med-DDPM, VolDiT, JiR, W4, real image. Each image row is followed by its absolute error map.

</details>

MAE, SSIM, the weighting ablation and the computational cost are in [docs/RESULTS.md](docs/RESULTS.md). Per-case
results, three-view comparisons for every task, the worst cases and the results on unseen scanners are in
[docs/GALLERY.md](docs/GALLERY.md). The limitations of the study are discussed in the paper.

## Installation

```bash
pip install -r requirements.txt
```

Training and inference need a CUDA GPU.

## Data

| `--task` | Translation | Data | L2 → W4 steps |
|---|---|---|---|
| `ct` | MRI → CT | SynthRAD2023 Task 1, brain | 20k → 60k |
| `flair` | T1W → FLAIR | MICCAI WMH 2017 | 5k → 15k |
| `t1ce` | T1W → T1CE | NTUH (in-house, not public) | 40k → 120k |

```bash
python prep/synthrad.py /path/to/SynthRAD2023/Task1/brain /path/to/data_ct
python prep/wmh.py /path/to/WMH /path/to/data_flair
```

## Training

```bash
bash run.sh --task ct --root /path/to/data_ct
```

This computes the weighted region `M` for the training cases, trains the L2 stage, continues with the W4 stage, and
writes predictions for the validation and test cases. Finished stages are skipped when the script is run again. The
steps can also be run one at a time:

```bash
python w4.py mask    --task ct --root DATA
python w4.py train   --task ct --stage l2 --root DATA
python w4.py train   --task ct --stage w4 --root DATA
```

Settings live in `configs/<task>.yaml` and `w4lib/config.py`; any of them can be overridden on the command line
(`--max_steps 100`).

## Inference

```bash
python w4.py predict --task ct --root DATA --ckpt runs/w4/latest.pt --name w4
```

The paper reports `latest.pt` (EMA weights of the final step) for every task.

## Not included

- Evaluation scripts for the metrics in the paper.
- Pretrained weights.
- Preprocessing and configuration files for SynthRAD2023 pelvis and SynthRAD2025. These experiments use the same recipe
  with 5k → 15k steps.
- The baselines (Med-DDPM, VolDiT, JiR).
- The NTUH data, which are in-house and not public.

## Using your own data

Write a preprocessing script that produces the folder layout in [docs/DETAILS.md](docs/DETAILS.md), copy one of the
files in `configs/`, and run `bash run.sh --task <name>`. Each case needs a registered source/target pair and a mask of
the region of interest.

## Code

`w4.py` contains the method and is meant to be read from top to bottom. `w4lib/` holds configuration, data loading and
checkpointing, `prep/` the preprocessing, and `meddpm/` the U-Net taken from Med-DDPM. Method details, the data layout,
tests and reproducibility notes are in [docs/DETAILS.md](docs/DETAILS.md).

## Citation

The paper is under review. Citation details will be added here once it is published.

## License and acknowledgements

Released under GPL-3.0 (see `LICENSE`). The network in `meddpm/` comes from
[Med-DDPM](https://github.com/mobaidoctor/med-ddpm) (GPL-3.0), which builds on
[guided-diffusion](https://github.com/openai/guided-diffusion) and
[denoising-diffusion-pytorch](https://github.com/lucidrains/denoising-diffusion-pytorch) (both MIT); their license texts
and the list of files we changed are in `meddpm/`. Claude (Anthropic) assisted with the organisation and documentation
of this repository.
