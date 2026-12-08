# Results gallery

## Synthetic samples: other MRI → CT regions

Sagittal, coronal and axial views of the test case with the lowest W4 error in each test set. The error maps are scaled
from 0 to 400 HU.

**SynthRAD2023 pelvis**

<table>
  <tr><th align="center">Input MRI</th><th align="center">Real CT</th></tr>
  <tr><td><img src="../assets/demo/mr2ct_pelvis_input.gif" alt="input" width="100%"></td><td><img src="../assets/demo/mr2ct_pelvis_real.gif" alt="real" width="100%"></td></tr>
  <tr><th align="center">W4 (synthetic CT)</th><th align="center">Absolute error</th></tr>
  <tr><td><img src="../assets/demo/mr2ct_pelvis_w4.gif" alt="w4" width="100%"></td><td><img src="../assets/demo/mr2ct_pelvis_error.gif" alt="error" width="100%"></td></tr>
</table>

**SynthRAD2025 head and neck**

<table>
  <tr><th align="center">Input MRI</th><th align="center">Real CT</th></tr>
  <tr><td><img src="../assets/demo/mr2ct_headneck_input.gif" alt="input" width="100%"></td><td><img src="../assets/demo/mr2ct_headneck_real.gif" alt="real" width="100%"></td></tr>
  <tr><th align="center">W4 (synthetic CT)</th><th align="center">Absolute error</th></tr>
  <tr><td><img src="../assets/demo/mr2ct_headneck_w4.gif" alt="w4" width="100%"></td><td><img src="../assets/demo/mr2ct_headneck_error.gif" alt="error" width="100%"></td></tr>
</table>

**SynthRAD2025 thorax**

<table>
  <tr><th align="center">Input MRI</th><th align="center">Real CT</th></tr>
  <tr><td><img src="../assets/demo/mr2ct_thorax_input.gif" alt="input" width="100%"></td><td><img src="../assets/demo/mr2ct_thorax_real.gif" alt="real" width="100%"></td></tr>
  <tr><th align="center">W4 (synthetic CT)</th><th align="center">Absolute error</th></tr>
  <tr><td><img src="../assets/demo/mr2ct_thorax_w4.gif" alt="w4" width="100%"></td><td><img src="../assets/demo/mr2ct_thorax_error.gif" alt="error" width="100%"></td></tr>
</table>

**SynthRAD2025 abdomen**

<table>
  <tr><th align="center">Input MRI</th><th align="center">Real CT</th></tr>
  <tr><td><img src="../assets/demo/mr2ct_abdomen_input.gif" alt="input" width="100%"></td><td><img src="../assets/demo/mr2ct_abdomen_real.gif" alt="real" width="100%"></td></tr>
  <tr><th align="center">W4 (synthetic CT)</th><th align="center">Absolute error</th></tr>
  <tr><td><img src="../assets/demo/mr2ct_abdomen_w4.gif" alt="w4" width="100%"></td><td><img src="../assets/demo/mr2ct_abdomen_error.gif" alt="error" width="100%"></td></tr>
</table>

## Figures from the paper

All figures come from the paper and its supplementary analyses. In the qualitative figures the columns are input,
Med-DDPM, VolDiT, JiR, **W4** and the real image; each image row is followed by its absolute error map, and the number in
each panel is the whole-volume MAE of that case (W4 in green). Every qualitative figure shows the test case with the
**median W4 error** for its task, a rule fixed before the figures were inspected.

### Per-case error
Each point is one test case. Outside WMH, W4 has a lower error than every baseline in at least 94 % of the test cases.

<p align="center"><img src="../assets/results/per_case_boxplots.png" alt="Per-case distribution of the main error metric" width="100%"></p>

### Downstream tasks
**Anatomical consistency of synthetic CT.** Dice between the segmentations of synthetic and real CT (SynthRAD2023,
18 cases each). Most of the lead of W4 is on bone.

<p align="center"><img src="../assets/results/anatomical_consistency.png" alt="Anatomical consistency" width="100%"></p>

**Tumour segmentation trained only on synthetic T1CE.** Cases at the 25th, 50th and 75th percentiles of the W4 Dice.
White contour: manual annotation; colour: prediction. Column 2 is the model trained on real T1CE.

<p align="center"><img src="../assets/results/tumour_segmentation.jpg" alt="Tumour segmentation trained on synthetic T1CE" width="100%"></p>

**White matter lesion volume.** Volumes segmented on synthetic FLAIR against those on real FLAIR (110 cases). W4 reaches
an ICC of 0.89 and underestimates large lesions (mean bias −3.0 mL).

<p align="center"><img src="../assets/results/lesion_volume_bland_altman.png" alt="Bland–Altman analysis of lesion volume" width="100%"></p>

### Unseen scanners
Lesion segmentation Dice per WMH centre; two scanners are absent from the training set. W4 keeps its advantage on the
GE 1.5T scanner but not on the Philips scanner, where its Dice is 0.178 against 0.771 on real FLAIR.

<p align="center"><img src="../assets/results/wmh_dice_per_centre.png" alt="Lesion Dice per centre" width="80%"></p>

### Full qualitative comparisons
#### MRI → CT: SynthRAD2023 brain and pelvis, SynthRAD2025 head and neck, thorax and abdomen (axial, coronal, sagittal)

<p align="center"><img src="../assets/results/qual_sr23_brain.jpg" alt="SynthRAD2023 brain" width="85%"></p>
<p align="center"><img src="../assets/results/qual_sr23_pelvis.jpg" alt="SynthRAD2023 pelvis" width="85%"></p>
<p align="center"><img src="../assets/results/qual_sr25_head_neck.jpg" alt="SynthRAD2025 head and neck" width="85%"></p>
<p align="center"><img src="../assets/results/qual_sr25_thorax.jpg" alt="SynthRAD2025 thorax" width="85%"></p>
<p align="center"><img src="../assets/results/qual_sr25_abdomen.jpg" alt="SynthRAD2025 abdomen" width="85%"></p>


#### T1W → FLAIR (WMH) and T1W → T1CE (NTUH), with zooms

<p align="center"><img src="../assets/results/qual_wmh_flair.jpg" alt="WMH T1W to FLAIR" width="85%"></p>
<p align="center"><img src="../assets/results/qual_ntuh_t1ce.jpg" alt="NTUH T1W to T1CE" width="85%"></p>


#### Worst case per task

The test case with the largest W4 error in each task. In six of the seven, W4 still has the lowest error of the four
methods; the exception is one WMH case in which W4 overestimates the signal of the white matter.

<p align="center"><img src="../assets/results/worst_cases.jpg" alt="Worst case per task" width="85%"></p>


### Further analyses
#### Per-case paired comparison with the best baseline

Points below the dashed line are cases in which W4 has the lower error.

<p align="center"><img src="../assets/results/per_case_paired.png" alt="Per-case paired comparison" width="100%"></p>


#### Distribution distance: feature embedding and PSNR against FID

Med3D features are pooled over the whole volume and are insensitive to fine texture; W4 is visibly smoother than the real
images.

<p align="center"><img src="../assets/results/feature_embedding_mds.png" alt="Feature embedding" width="100%"></p>
<p align="center"><img src="../assets/results/psnr_vs_fid.png" alt="PSNR against FID" width="100%"></p>


#### Training curves: validation MSE of the final models

Grey: L2 stage; green: weighted stage. All tasks use the final step.

<p align="center"><img src="../assets/results/validation_curves.png" alt="Validation curves" width="100%"></p>
