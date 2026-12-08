# Full results

All numbers are copied from the paper (test sets, mean over cases). **Bold** marks the best of the four methods.

## Image similarity
| Test set (n) | Metric | Med-DDPM | VolDiT | JiR | W4 |
|---|---|---|---|---|---|
| NTUH T1W→T1CE (244 scans) | z-MAE ↓ | 0.344 | 0.365 | 0.390 | **0.263** |
| | PSNR (dB) ↑ | 25.08 | 24.00 | 24.01 | **27.18** |
| | MS-SSIM ↑ | 0.9241 | 0.9169 | 0.9019 | **0.9543** |
| | Enhancement-region MAE ↓ | 2.280 | 2.328 | 2.155 | **1.232** |
| SynthRAD2023 brain MRI→CT (18) | MAE (HU) ↓ | 124.0 | 133.1 | 97.0 | **77.2** |
| | PSNR (dB) ↑ | 25.59 | 23.96 | 26.78 | **27.34** |
| | SSIM ↑ | 0.774 | 0.734 | 0.830 | **0.861** |
| SynthRAD2023 pelvis MRI→CT (18) | MAE (HU) ↓ | 135.2 | 243.4 | 106.3 | **73.5** |
| | PSNR (dB) ↑ | 24.89 | 22.48 | 26.34 | **28.80** |
| | SSIM ↑ | 0.745 | 0.697 | 0.769 | **0.840** |
| SynthRAD2025 head and neck MRI→CT (16) | MAE (HU) ↓ | 195.3 | 243.0 | 199.7 | **147.0** |
| | PSNR (dB) ↑ | 21.80 | 21.53 | 21.97 | **24.38** |
| | SSIM ↑ | 0.599 | 0.586 | 0.589 | **0.715** |
| SynthRAD2025 thorax MRI→CT (18) | MAE (HU) ↓ | 184.3 | 187.6 | 165.9 | **126.3** |
| | PSNR (dB) ↑ | 23.36 | 23.69 | 24.45 | **25.87** |
| | SSIM ↑ | 0.644 | 0.643 | 0.650 | **0.728** |
| SynthRAD2025 abdomen MRI→CT (18) | MAE (HU) ↓ | 180.0 | 185.2 | 159.4 | **125.9** |
| | PSNR (dB) ↑ | 22.86 | 23.27 | 24.14 | **25.51** |
| | SSIM ↑ | 0.661 | 0.660 | 0.666 | **0.734** |
| WMH T1W→FLAIR (110) | MAE ↓ | 0.115 | 0.149 | 0.159 | **0.095** |
| | PSNR (dB) ↑ | 25.53 | 23.17 | 22.93 | **27.08** |
| | SSIM ↑ | 0.705 | 0.529 | 0.569 | **0.765** |

Every comparison with W4 gave p < 0.003 (paired two-sided Wilcoxon signed-rank test, no correction for multiple
comparisons). The 244 NTUH scans come from 223 patients.

## Downstream segmentation
| Task | Metric | Med-DDPM | VolDiT | JiR | W4 | Real |
|---|---|---|---|---|---|---|
| SynthRAD2023 brain tissue consistency | mean Dice ↑ | 0.812 | 0.668 | 0.771 | **0.835** | – |
| SynthRAD2023 pelvic organ consistency | mean Dice ↑ | 0.785 | 0.395 | 0.539 | **0.790** | – |
| WMH lesion segmentation (110) | Dice ↑ | 0.357 | 0.029 | 0.002 | **0.513** | 0.793 |
| | lesion F1 ↑ | 0.228 | 0.070 | 0.010 | **0.359** | 0.777 |
| Tumour segmentation, synthetic only (protocol B, 120) | Dice ↑ | 0.087 | 0.269 | 0.379 | **0.540** | 0.645 |
| Tumour segmentation, synthetic only (protocol A, 120×3) | Dice ↑ | 0.223 | 0.420 | 0.396 | **0.605** | 0.645 |
| Tumour segmentation, half real + half synthetic (B) | Dice ↑ | **0.637** | 0.618 | 0.622 | 0.620 | 0.645 |
| Tumour segmentation, all real + all synthetic (B) | Dice ↑ | **0.642** | 0.631 | 0.596 | 0.597 | 0.645 |

*Real*: the same segmentation model applied to real FLAIR (WMH), or nnU-Net trained on real T1CE (tumour segmentation);
not applicable to anatomical consistency, where the real CT is the reference. W4 leads when the synthetic images are used
on their own; when real images are also used for training, the four methods differ by less than 0.05 and W4 does not lead.

## Effect of region weighting
| Data | Variant | MAE ↓ | PSNR (dB) ↑ | SSIM ↑ | Region MAE ↓ |
|---|---|---|---|---|---|
| NTUH | L2 (no weighting) | 0.264 | 27.27 | 0.9551 | 1.397 |
| | W4 | 0.263 | 27.18 | 0.9543 | **1.232** |
| WMH (seed 42) | W4 | 0.0925 | 27.23 | 0.7695 | **0.1504** |
| | A: no weighting | 0.0901 | 27.47 | 0.7757 | 0.1725 |
| | B: weight the brightest 2 % of the target | 0.0917 | 27.30 | 0.7723 | 0.1506 |
| | C: absolute residual | 0.0937 | 27.15 | 0.7678 | 0.1609 |
| | D: no two-stage schedule | 0.0941 | 27.12 | 0.7694 | 0.1569 |

MAE / SSIM / region MAE are z-MAE / MS-SSIM / enhancement-region MAE for NTUH and MAE / SSIM / lesion MAE (inside the
manual annotation) for WMH. Weighting lowers the error in the targeted region (NTUH −11.8 %; WMH about −11 % on average
over three seeds) at a small cost in global PSNR (−0.09 dB and −0.26 dB). In this ablation, weighting the brightest 2 % of
the target (B) gave a similar lesion MAE, and dropping the two-stage schedule (D) did not differ significantly
(p = 0.079); C and D used a single seed. The WMH rows are a rerun of all variants on one GPU, so the W4 row differs
slightly from the WMH row of the image-similarity table in the README (MAE 0.095), which comes from a separate training run.

![Weighted region M per task](../assets/fig3_weighted_regions.png)

*Weighted region `M` for one training case per task: source, target, positive residual of the linear fit, and `M`
(yellow). `M` covers enhancing structures (including normally enhancing venous sinuses and dura) in T1CE synthesis,
almost only bone in CT synthesis, and periventricular lesions together with much grey matter in FLAIR synthesis.*

## Computational cost (WMH, NVIDIA H200)
| Method | Network evaluations | Parameters | Inference per case (s) | Peak memory (GiB) |
|---|---|---|---|---|
| Med-DDPM | 226 | 39.8M | 137.8 | 7.64 |
| VolDiT | 1 | 129.3M | 0.16 | 1.76 |
| JiR | 1 | 105.7M | 0.04 | 5.17 |
| W4 | 1 | 39.8M | 0.59 | 5.59 |

W4 uses the same network as Med-DDPM and is about 230 times faster at inference; the one-step baselines VolDiT and JiR
are faster still.
