# Evaluation

These scripts compute the metrics reported in the paper, except the lesion-volume agreement (ICC) and the bootstrap
intervals of the NTUH tumour segmentation. All methods (W4, Med-DDPM, VolDiT, JiR) are scored by the same
code on the same test cases.

**Inputs.** Each script reads the preprocessed data written by `prep/*.py` (`<root>/prep/<split>/{tgt,mask,meta}`)
and a folder of predictions, one `<case>.npy` per test case on the same crop grid and `[-1, 1]` scale as `tgt`
(for W4 this is what `python w4.py predict` writes to `<root>/unified/aux/<split>/<name>/`). SynthRAD image and
segmentation metrics are computed on the **original** image grid, so they also need the official data folder (`--raw`).

**Requirements.** `numpy`, `scipy`, `pandas`, `scikit-image`, `nibabel`, `SimpleITK`, `torch` (all in
`requirements.txt`). The downstream segmentation metrics also need
[TotalSegmentator](https://github.com/wasserth/TotalSegmentator) 2.18.0,
[CTseg](https://github.com/WCHN/CTseg) v1.0.3 (SPM12 standalone + MATLAB Runtime) and
[nnU-Net](https://github.com/MIC-DKFZ/nnUNet) v2.

## Overview

| Paper result | Metric | Script |
|---|---|---|
| Image similarity, SynthRAD2023/2025 (MRI → CT) | MAE (HU), PSNR, SSIM in the body mask | `synthrad_image.py` |
| Image similarity, WMH (T1W → FLAIR) | MAE, PSNR, SSIM in the head mask, lesion MAE | `wmh_image.py` |
| Image similarity, NTUH (T1W → T1CE, in-house) | z-MAE, PSNR, MS-SSIM, enhancement-region MAE, proxy Dice | `ntuh_metrics.py` |
| Anatomical consistency, SynthRAD2023 brain | CTseg Dice (GM, CSF, bone, soft tissue) | `ctseg_dice.py` |
| Anatomical consistency, SynthRAD2023 pelvis, SynthRAD2025 | TotalSegmentator Dice | `ts_dice.py` |
| WMH lesion segmentation of synthetic FLAIR | Dice, HD95, AVD, lesion recall, lesion F1 (official challenge metrics) | `wmh_to_native.py`, nnU-Net, `wmh_lesion.py` |
| Distribution distance | FID, MMD² of Med3D features | `med3d_features.py`, `fid_mmd.py` |
| Mean ± SD, paired Wilcoxon test against W4 | | `stats.py` |

Every script writes one CSV row per test case; `python evaluation/<script>.py -h` lists all options.

## Image similarity

```bash
# SynthRAD2023 brain (pelvis: same command with the pelvis folders)
python evaluation/synthrad_image.py --raw /path/to/SynthRAD2023/Task1/brain --root /path/to/data_ct \
    --pred_dir /path/to/data_ct/unified/aux/test/w4 --split test --out results/sr23_brain_w4.csv
# SynthRAD2025: --raw points to the folder that holds HN/, TH/ and AB/; the CSV has a `region` column
python evaluation/synthrad_image.py --raw /path/to/synthRAD2025_Task1_Train/Task1 --root /path/to/data_sr25 \
    --pred_dir /path/to/pred/w4 --out results/sr25_w4.csv
# WMH
python evaluation/wmh_image.py --root /path/to/data_flair --pred_dir /path/to/data_flair/unified/aux/test/w4 \
    --out results/wmh_w4.csv
```

- **SynthRAD** uses the official SynthRAD2023 image metrics (`mae`, `psnr`, `ssim` from
  [SynthRAD2023/metrics](https://github.com/SynthRAD2023/metrics)). The prediction is mapped to HU (`v * 2012 + 988`) and
  pasted into the original grid (-1024 HU outside the crop). It is then compared with the original, unclipped CT inside the provided mask.
  PSNR and SSIM clip to [-1024, 3000] HU (data range 4024).
- **WMH** scores FLAIR in P95 units (`(v + 1) / 2 * 3`, data range 3) inside the head mask. SSIM uses a Gaussian window
  (σ = 1.5) with outside-mask voxels set to 0 and is averaged over the mask. The lesion MAE is taken over the WMH voxels.
- **NTUH** data are not public. `ntuh_metrics.py` documents the metrics and applies them to any T1W → T1CE data with a brain mask:
  - Every volume is z-scored inside the brain.
  - MAE, PSNR and MS-SSIM come from the SynthRAD2025 metrics, with the range set to [-3, 7].
  - The proxy enhancement region is the top 2 % positive residual of a linear T1W fit of the real T1CE.

## Downstream segmentation

**Anatomical consistency of synthetic CT.** The real CT and each synthetic CT (−1024 HU outside the mask) are segmented
with the same tool. The score is the Dice between the two segmentations, both intersected with the mask. The reference is the segmentation
of the real CT, so these tables have no row for the real CT.

```bash
python evaluation/ctseg_dice.py --raw /path/to/SynthRAD2023/Task1/brain --root /path/to/data_ct \
    --pred W4 /path/to/pred/w4 --pred JiR /path/to/pred/jir --ctseg /path/to/ctseg_standalone \
    --work work/ctseg --out_dir results
python evaluation/ts_dice.py --dataset pelvis --raw /path/to/SynthRAD2023/Task1/pelvis --root /path/to/data_pelvis \
    --pred W4 /path/to/pred/w4 --work work/ts_pelvis --out_dir results
python evaluation/ts_dice.py --dataset sr25 --raw /path/to/synthRAD2025_Task1_Train/Task1 --root /path/to/data_sr25 \
    --pred W4 /path/to/pred/w4 --work work/ts_sr25 --out_dir results
```

**WMH lesion segmentation of synthetic FLAIR.**
1. Train an nnU-Net (3d_fullres, fold `all`) on the real FLAIR of all 60 official training cases.
2. Run it on the real and on each synthetic test FLAIR. Both are on the native FLAIR grid.
3. Score its output with the official challenge metrics.

The row *Real FLAIR* in the paper is step 2 run on the real test FLAIR.

```bash
export nnUNet_raw=... nnUNet_preprocessed=... nnUNet_results=...
D=$nnUNet_raw/Dataset601_WMHFLAIR
python evaluation/wmh_to_native.py real --root /path/to/data_flair --out $D          # imagesTr, labelsTr, imagesTs_real
nnUNetv2_plan_and_preprocess -d 601 -c 3d_fullres --verify_dataset_integrity
nnUNetv2_train 601 3d_fullres all
python evaluation/wmh_to_native.py pred --root /path/to/data_flair --out $D \
    --pred_dir /path/to/data_flair/unified/aux/test/w4 --name w4                     # imagesTs_w4
for n in real w4; do
  nnUNetv2_predict -i $D/imagesTs_$n -o pred/$n -d 601 -c 3d_fullres -f all
  python evaluation/wmh_lesion.py --data /path/to/WMH --seg_dir pred/$n --out results/wmh_seg_$n.csv
done
```

`--data` is the official WMH data folder; each case's truth is `<data>/<official_folder>/wmh.nii.gz` with
`official_folder` from [`splits/wmh2017.csv`](../splits/wmh2017.csv).

**Tumour segmentation (NTUH, in-house).** An nnU-Net (3d_fullres) is trained on synthetic T1CE and tested on real T1CE.
Differences in Dice between methods are reported with 95 % patient-level bootstrap intervals (10,000 resamples). The data
are not public, so no script is provided for this experiment.

## Distribution distance (FID, MMD²)

Following HA-GAN, every real and synthetic test volume is embedded with the MedicalNet (Med3D) 3D ResNet-50. Its
segmentation head is replaced by global average pooling, giving a 2048-d feature. The volume is fed on its preprocessing grid in [-1, 1]
with -1 outside the mask, without resizing.

1. Download `resnet_50_23dataset.pth` (md5 `dcc9a455f6fcda8175768875013468f0`) from the
   [MedicalNet](https://github.com/Tencent/MedicalNet) release
   ([Google Drive](https://drive.google.com/file/d/13tnSvXY7oDIEloNFiGTsjUIYfS3g3BfG/view?usp=sharing) or
   [Tencent Weiyun](https://share.weiyun.com/55sZyIx), folder `pretrain/`).
2. Extract features and compute the distances:

```bash
python evaluation/med3d_features.py --root /path/to/data_ct --weights pretrain/resnet_50_23dataset.pth \
    --pred Med-DDPM /path/to/pred/meddpm --pred VolDiT /path/to/pred/voldit --pred JiR /path/to/pred/jir \
    --pred W4 /path/to/pred/w4 --out results/feat_sr23_brain.npz
python evaluation/fid_mmd.py results/feat_sr23_brain.npz --out results/fid_mmd_sr23_brain.csv
```

- **FID** is the Fréchet distance between Gaussian fits of the real and synthetic features. With fewer cases than
  feature dimensions, the covariance matrices are rank-deficient, and a general matrix square root is numerically unstable.
  `fid_mmd.py` uses the exact identity tr((Σ<sub>r</sub>Σ<sub>s</sub>)<sup>½</sup>) = ‖A Bᵀ‖<sub>*</sub> / (n − 1) instead, where A and B are the centred feature
  matrices.
- **MMD²** uses a Gaussian kernel, exp(−‖a − b‖² / 2σ²), whose σ is the median pairwise distance of the pooled features.
  Real and synthetic volumes are paired by case, so the paired unbiased U-statistic is used and same-case terms are
  excluded from the cross term.
- **± values** are the SD over 1000 bootstrap resamples of the cases. The SD varies slightly with `--seed`.
- The paper reports FID and MMD² × 10³ and pools the three SynthRAD2025 regions.
- For the NTUH images, which are in scanner units, each scan was z-scored in the brain mask, clipped to [-3, 3] and
  divided by 3 before feature extraction.

## Statistics

```bash
python evaluation/stats.py --csv Med-DDPM results/sr23_brain_meddpm.csv --csv VolDiT results/sr23_brain_voldit.csv \
    --csv JiR results/sr23_brain_jir.csv --csv W4 results/sr23_brain_w4.csv --ref W4 --out results/stats_sr23_brain.csv
# SynthRAD2025 per region: add --region HN (or TH, AB)
```

Mean ± SD over the test cases, and a paired two-sided Wilcoxon signed-rank test of each method against W4 on the same cases, without
multiple-comparison correction.

## Reproducibility check

We re-ran these scripts on our stored test predictions of the four public data sets and compared them with the per-case
values behind the paper's tables:

- image metrics (all methods, all data sets), WMH lesion metrics (real FLAIR and all methods), TotalSegmentator Dice
  (pelvis, SynthRAD2025; from the stored segmentations), `stats.py` (means, SDs, p-values) and the native-grid FLAIR
  written by `wmh_to_native.py`: identical (maximum difference 0);
- FID and MMD² from the stored features: identical point estimates at the reported precision; bootstrap SDs within
  resampling variation;
- Med3D features (2 cases, on CPU instead of the GPU used for the paper): maximum relative difference 7 × 10⁻⁴.

`ctseg_dice.py` was not re-run (the CTseg installation is no longer available on our server); it uses the same
pasting and Dice code as `ts_dice.py`.

## References

- Med3D / MedicalNet: S. Chen, K. Ma, Y. Zheng. *Med3D: Transfer Learning for 3D Medical Image Analysis.*
  arXiv:1904.00625, 2019. https://arxiv.org/abs/1904.00625
- HA-GAN: L. Sun, J. Chen, Y. Xu, M. Gong, K. Yu, K. Batmanghelich. *Hierarchical Amortized GAN for 3D High
  Resolution Medical Image Synthesis.* IEEE JBHI 26(8):3966–3975, 2022. https://github.com/batmanlab/HA-GAN
- FID: M. Heusel et al. *GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium.* NeurIPS 2017.
- MMD: A. Gretton et al. *A Kernel Two-Sample Test.* JMLR 13:723–773, 2012.
- SynthRAD2023 metrics: https://github.com/SynthRAD2023/metrics; SynthRAD2025 metrics: https://github.com/SynthRAD2025/metrics
- WMH challenge metrics: H. J. Kuijf et al. *Standardized Assessment of Automatic Segmentation of White Matter
  Hyperintensities and Results of the WMH Segmentation Challenge.* IEEE TMI 38(11):2556–2568, 2019.
- CTseg: M. Brudfors et al. *Flexible Bayesian Modelling for Nonlinear Image Registration.* MICCAI 2020.
  https://github.com/WCHN/CTseg
- TotalSegmentator: J. Wasserthal et al. *TotalSegmentator: Robust Segmentation of 104 Anatomic Structures in CT
  Images.* Radiology: AI 5(5):e230024, 2023.
- nnU-Net: F. Isensee et al. *nnU-Net: a self-configuring method for deep learning-based biomedical image
  segmentation.* Nature Methods 18:203–211, 2021.
