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

**T1W → FLAIR** (WMH)

<table>
  <tr><th align="center">Input T1W</th><th align="center">Real FLAIR</th></tr>
  <tr><td><img src="assets/demo/t1w2flair_input.gif" alt="input" width="100%"></td><td><img src="assets/demo/t1w2flair_real.gif" alt="real" width="100%"></td></tr>
  <tr><th align="center">W4 (synthetic FLAIR)</th><th align="center">Absolute error</th></tr>
  <tr><td><img src="assets/demo/t1w2flair_w4.gif" alt="w4" width="100%"></td><td><img src="assets/demo/t1w2flair_error.gif" alt="error" width="100%"></td></tr>
</table>

**T1W → T1CE** (NTUH, shown inside the brain mask)

<table>
  <tr><th align="center">Input T1W</th><th align="center">Real T1CE</th></tr>
  <tr><td><img src="assets/demo/t1w2t1ce_input.gif" alt="input" width="100%"></td><td><img src="assets/demo/t1w2t1ce_real.gif" alt="real" width="100%"></td></tr>
  <tr><th align="center">W4 (synthetic T1CE)</th><th align="center">Absolute error</th></tr>
  <tr><td><img src="assets/demo/t1w2t1ce_w4.gif" alt="w4" width="100%"></td><td><img src="assets/demo/t1w2t1ce_error.gif" alt="error" width="100%"></td></tr>
</table>

<details>
<summary>More MRI → CT samples: pelvis, head and neck, thorax and abdomen</summary>
<br>

**SynthRAD2023 pelvis**

<table>
  <tr><th align="center">Input MRI</th><th align="center">Real CT</th></tr>
  <tr><td><img src="assets/demo/mr2ct_pelvis_input.gif" alt="input" width="100%"></td><td><img src="assets/demo/mr2ct_pelvis_real.gif" alt="real" width="100%"></td></tr>
  <tr><th align="center">W4 (synthetic CT)</th><th align="center">Absolute error</th></tr>
  <tr><td><img src="assets/demo/mr2ct_pelvis_w4.gif" alt="w4" width="100%"></td><td><img src="assets/demo/mr2ct_pelvis_error.gif" alt="error" width="100%"></td></tr>
</table>

**SynthRAD2025 head and neck**

<table>
  <tr><th align="center">Input MRI</th><th align="center">Real CT</th></tr>
  <tr><td><img src="assets/demo/mr2ct_headneck_input.gif" alt="input" width="100%"></td><td><img src="assets/demo/mr2ct_headneck_real.gif" alt="real" width="100%"></td></tr>
  <tr><th align="center">W4 (synthetic CT)</th><th align="center">Absolute error</th></tr>
  <tr><td><img src="assets/demo/mr2ct_headneck_w4.gif" alt="w4" width="100%"></td><td><img src="assets/demo/mr2ct_headneck_error.gif" alt="error" width="100%"></td></tr>
</table>

**SynthRAD2025 thorax**

<table>
  <tr><th align="center">Input MRI</th><th align="center">Real CT</th></tr>
  <tr><td><img src="assets/demo/mr2ct_thorax_input.gif" alt="input" width="100%"></td><td><img src="assets/demo/mr2ct_thorax_real.gif" alt="real" width="100%"></td></tr>
  <tr><th align="center">W4 (synthetic CT)</th><th align="center">Absolute error</th></tr>
  <tr><td><img src="assets/demo/mr2ct_thorax_w4.gif" alt="w4" width="100%"></td><td><img src="assets/demo/mr2ct_thorax_error.gif" alt="error" width="100%"></td></tr>
</table>

**SynthRAD2025 abdomen**

<table>
  <tr><th align="center">Input MRI</th><th align="center">Real CT</th></tr>
  <tr><td><img src="assets/demo/mr2ct_abdomen_input.gif" alt="input" width="100%"></td><td><img src="assets/demo/mr2ct_abdomen_real.gif" alt="real" width="100%"></td></tr>
  <tr><th align="center">W4 (synthetic CT)</th><th align="center">Absolute error</th></tr>
  <tr><td><img src="assets/demo/mr2ct_abdomen_w4.gif" alt="w4" width="100%"></td><td><img src="assets/demo/mr2ct_abdomen_error.gif" alt="error" width="100%"></td></tr>
</table>

The error maps are scaled from 0 to 400 HU.

</details>

## Results

PSNR (dB) on the test sets, higher is better.

<table>
  <tr><th width="356" align="left">Test set (cases)</th><th width="120" align="center">Med&#8209;DDPM</th><th width="120" align="center">VolDiT</th><th width="120" align="center">JiR</th><th width="120" align="center">W4</th></tr>
  <tr><td align="left">NTUH T1W → T1CE (244)</td><td align="center">25.08</td><td align="center">24.00</td><td align="center">24.01</td><td align="center"><b>27.18</b></td></tr>
  <tr><td align="left">SynthRAD2023 brain MRI → CT (18)</td><td align="center">25.59</td><td align="center">23.96</td><td align="center">26.78</td><td align="center"><b>27.34</b></td></tr>
  <tr><td align="left">SynthRAD2023 pelvis MRI → CT (18)</td><td align="center">24.89</td><td align="center">22.48</td><td align="center">26.34</td><td align="center"><b>28.80</b></td></tr>
  <tr><td align="left">SynthRAD2025 head and neck MRI → CT (16)</td><td align="center">21.80</td><td align="center">21.53</td><td align="center">21.97</td><td align="center"><b>24.38</b></td></tr>
  <tr><td align="left">SynthRAD2025 thorax MRI → CT (18)</td><td align="center">23.36</td><td align="center">23.69</td><td align="center">24.45</td><td align="center"><b>25.87</b></td></tr>
  <tr><td align="left">SynthRAD2025 abdomen MRI → CT (18)</td><td align="center">22.86</td><td align="center">23.27</td><td align="center">24.14</td><td align="center"><b>25.51</b></td></tr>
  <tr><td align="left">WMH T1W → FLAIR (110)</td><td align="center">25.53</td><td align="center">23.17</td><td align="center">22.93</td><td align="center"><b>27.08</b></td></tr>
</table>

Segmentation Dice when the synthetic images are used on their own, higher is better. The last column is the same
task with real images.

<table>
  <tr><th width="376" align="left">Downstream task</th><th width="113" align="center">Med&#8209;DDPM</th><th width="87" align="center">VolDiT</th><th width="87" align="center">JiR</th><th width="87" align="center">W4</th><th width="86" align="center">Real</th></tr>
  <tr><td align="left">Lesion segmentation on synthetic FLAIR</td><td align="center">0.357</td><td align="center">0.029</td><td align="center">0.002</td><td align="center"><b>0.513</b></td><td align="center">0.793</td></tr>
  <tr><td align="left">Tumour segmentation from synthetic T1CE</td><td align="center">0.087</td><td align="center">0.269</td><td align="center">0.379</td><td align="center"><b>0.540</b></td><td align="center">0.645</td></tr>
</table>

Numbers are test-set means from the paper. The three baselines were retrained on the same splits and scored with the
same code. W4 shares its 39.8M-parameter network with Med-DDPM and takes 0.59 s per WMH volume (Med-DDPM: 137.8 s).

<details>
<summary>Comparison with the baselines on the median test case of each task</summary>
<br>
<p align="center"><img src="assets/fig2_qualitative.png" alt="Median test case per task" width="62%"></p>

Columns: input, Med-DDPM, VolDiT, JiR, W4, real image. Each image row is followed by its absolute error map.

</details>

## Installation

```bash
pip install -r requirements.txt
```

Training and inference need a CUDA GPU.

## Data

<table>
  <tr><th width="120" align="left"><code>--task</code></th><th width="200" align="center">Translation</th><th width="316" align="center">Data</th><th width="200" align="center">L2 → W4 steps</th></tr>
  <tr><td align="left"><code>ct</code></td><td align="center">MRI → CT</td><td align="center"><a href="https://doi.org/10.5281/zenodo.7260705">SynthRAD2023</a> Task 1, brain</td><td align="center">20k → 60k</td></tr>
  <tr><td align="left"><code>flair</code></td><td align="center">T1W → FLAIR</td><td align="center"><a href="https://doi.org/10.34894/AECRSD">MICCAI WMH 2017</a></td><td align="center">5k → 15k</td></tr>
  <tr><td align="left"><code>t1ce</code></td><td align="center">T1W → T1CE</td><td align="center">NTUH (in-house, not public)</td><td align="center">40k → 120k</td></tr>
</table>

The other MRI → CT experiments of the paper use SynthRAD2023 Task 1 pelvis and
[SynthRAD2025](https://doi.org/10.5281/zenodo.14918089) Task 1 (head and neck, thorax, abdomen).

<table>
  <tr><th width="316" align="left">Data set</th><th width="130" align="center">Train</th><th width="130" align="center">Validation</th><th width="130" align="center">Test</th><th width="130" align="center">Seed</th></tr>
  <tr><td align="left">NTUH (scans)</td><td align="center">2161</td><td align="center">269</td><td align="center">244</td><td align="center">0</td></tr>
  <tr><td align="left">SynthRAD2023 brain</td><td align="center">144</td><td align="center">18</td><td align="center">18</td><td align="center">42</td></tr>
  <tr><td align="left">SynthRAD2023 pelvis</td><td align="center">144</td><td align="center">18</td><td align="center">18</td><td align="center">42</td></tr>
  <tr><td align="left">SynthRAD2025 (three regions)</td><td align="center">411</td><td align="center">50</td><td align="center">52</td><td align="center">42</td></tr>
  <tr><td align="left">MICCAI WMH 2017</td><td align="center">54</td><td align="center">6</td><td align="center">110</td><td align="center">42</td></tr>
</table>

SynthRAD is split 80/10/10, stratified by centre (and by region for SynthRAD2025). NTUH is split by patient
(1991/250/223 patients); the test scans are those with tumour annotations. WMH uses the official test set, and
six of the 60 official training cases (two per centre) for validation.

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

## Acknowledgements

The sample images of SynthRAD2023, SynthRAD2025 and the WMH Segmentation Challenge are shown under the CC BY-NC 4.0
licence of these data sets (Thummerer et al., *Medical Physics* 2023 and 2025; Kuijf et al., *IEEE TMI* 2019).
Claude (Anthropic) assisted with the organisation and documentation of this repository.
