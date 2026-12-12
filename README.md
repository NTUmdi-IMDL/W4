# W4: Region-Weighted Full-Volume 3D Regression for Medical Image Translation

Code for "Region-Weighted Full-Volume 3D Regression for Medical Image Translation Across Contrast, Modality, and
Sequence" (Shao-Yang Hung, Chia Hsuan Chang, Zolnamar Dorjsembe, Furen Xiao), under review at MIDL 2027.

W4 is a 3D U-Net trained by direct regression. It predicts the whole target volume in one forward pass, and its loss
gives more weight to the voxels that a linear intensity mapping of the source image cannot explain. We use it for
T1W → T1CE, MRI → CT and T1W → FLAIR.

<p align="center"><img src="assets/fig1_overview.png" alt="Overview of W4" width="92%"></p>

<p align="center"><a href="#synthetic-samples">Samples</a> · <a href="#results">Results</a> · <a href="#baselines">Baselines</a> · <a href="#usage">Usage</a> (<a href="#2-data">data</a>, <a href="#3-training">training</a>, <a href="#4-pretrained-checkpoints">checkpoints</a>, <a href="#5-inference-and-evaluation">evaluation</a>) · <a href="#citation">Citation</a></p>

## Synthetic samples

The test case with the lowest W4 error in each data set, in sagittal, coronal and axial views.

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

PSNR (dB) on the test sets.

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

Segmentation Dice using synthetic images only; *Real* is the same task with real images.

<table>
  <tr><th width="376" align="left">Downstream task</th><th width="113" align="center">Med&#8209;DDPM</th><th width="87" align="center">VolDiT</th><th width="87" align="center">JiR</th><th width="87" align="center">W4</th><th width="86" align="center">Real</th></tr>
  <tr><td align="left">Lesion segmentation on synthetic FLAIR</td><td align="center">0.357</td><td align="center">0.029</td><td align="center">0.002</td><td align="center"><b>0.513</b></td><td align="center">0.793</td></tr>
  <tr><td align="left">Tumour segmentation from synthetic T1CE</td><td align="center">0.087</td><td align="center">0.269</td><td align="center">0.379</td><td align="center"><b>0.540</b></td><td align="center">0.645</td></tr>
</table>

The baselines were retrained on the same splits and scored with the same code. W4 has 39.8M parameters and takes
0.59 s per WMH volume (Med-DDPM: 137.8 s).

<details>
<summary>Comparison with the baselines on the median test case of each task</summary>
<br>
<p align="center"><img src="assets/fig2_qualitative.png" alt="Median test case per task" width="62%"></p>

Columns: input, Med-DDPM, VolDiT, JiR, W4, real image. Each image row is followed by its absolute error map.

</details>

## Baselines

Adapted to the shared splits and input sizes as described in Appendix B of the paper.

<table>
  <tr><th width="110" align="left">Method</th><th width="468" align="left">Paper</th><th width="130" align="center">Official code</th><th width="130" align="center">Adapted code</th></tr>
  <tr><td align="left">Med&#8209;DDPM</td><td align="left">Dorjsembe et al., <a href="https://doi.org/10.1109/JBHI.2024.3385504">Conditional Diffusion Models for Semantic 3D Brain MRI Synthesis</a>, IEEE JBHI 2024</td><td align="center"><a href="https://github.com/mobaidoctor/med-ddpm">GitHub</a></td><td align="center"><a href="baselines/meddpm"><code>baselines/meddpm</code></a></td></tr>
  <tr><td align="left">VolDiT</td><td align="left">Seyfarth et al., <a href="https://doi.org/10.1007/978-3-032-38189-7_57">VolDiT: Controllable Volumetric Medical Image Synthesis with Diffusion Transformers</a>, MICCAI 2026</td><td align="center"><a href="https://github.com/Cardio-AI/voldit">GitHub</a></td><td align="center"><a href="baselines/voldit"><code>baselines/voldit</code></a></td></tr>
  <tr><td align="left">JiR</td><td align="left">Mei et al., <a href="https://doi.org/10.1007/978-3-032-38189-7_54">Time Matters: Rethinking Diffusion and Flow Models in One-Step Medical Image Translation</a>, MICCAI 2026</td><td align="center"><a href="https://github.com/siyuan-mei/JiR">GitHub</a></td><td align="center"><a href="baselines/jir"><code>baselines/jir</code></a></td></tr>
</table>

## Usage

### 1. Installation

```bash
pip install -r requirements.txt
```

Training and inference need a CUDA GPU.

### 2. Data

<table>
  <tr><th width="262" align="left">Data set</th><th width="110" align="center">Website</th><th width="90" align="center">Download</th><th width="54" align="center">Train</th><th width="50" align="center">Val</th><th width="50" align="center">Test</th><th width="222" align="center">Split (CSV)</th></tr>
  <tr><td align="left">SynthRAD2023 brain</td><td align="center"><a href="https://synthrad2023.grand-challenge.org/">synthrad2023</a></td><td align="center"><a href="https://doi.org/10.5281/zenodo.7260705">Zenodo</a></td><td align="center">144</td><td align="center">18</td><td align="center">18</td><td align="center"><a href="splits/synthrad2023_brain.csv">synthrad2023_brain.csv</a></td></tr>
  <tr><td align="left">SynthRAD2023 pelvis</td><td align="center"><a href="https://synthrad2023.grand-challenge.org/">synthrad2023</a></td><td align="center"><a href="https://doi.org/10.5281/zenodo.7260705">Zenodo</a></td><td align="center">144</td><td align="center">18</td><td align="center">18</td><td align="center"><a href="splits/synthrad2023_pelvis.csv">synthrad2023_pelvis.csv</a></td></tr>
  <tr><td align="left">SynthRAD2025</td><td align="center"><a href="https://synthrad2025.grand-challenge.org/">synthrad2025</a></td><td align="center"><a href="https://synthrad2025.grand-challenge.org/data">Data page</a></td><td align="center">411</td><td align="center">50</td><td align="center">52</td><td align="center"><a href="splits/synthrad2025.csv">synthrad2025.csv</a></td></tr>
  <tr><td align="left">MICCAI WMH 2017</td><td align="center"><a href="https://wmh.isi.uu.nl/">wmh.isi.uu.nl</a></td><td align="center"><a href="https://doi.org/10.34894/AECRSD">DataverseNL</a></td><td align="center">54</td><td align="center">6</td><td align="center">110</td><td align="center"><a href="splits/wmh2017.csv">wmh2017.csv</a></td></tr>
</table>

[`splits/`](splits) lists the split of every case. SynthRAD: 80/10/10, stratified by centre (SynthRAD2025: region and
centre), seed 42. WMH: the official test set, with six official training cases (two per centre) for validation.

```bash
python prep/synthrad.py /path/to/SynthRAD2023/Task1/brain /path/to/data_ct
python prep/synthrad.py --dataset pelvis /path/to/SynthRAD2023/Task1/pelvis /path/to/data_pelvis
python prep/synthrad.py --dataset sr25 /path/to/synthRAD2025_Task1_Train/Task1 /path/to/data_sr25
python prep/wmh.py /path/to/WMH /path/to/data_flair
```

The preprocessed SynthRAD arrays, meta files and splits are bit-identical to those used for the paper (all pelvis and
SynthRAD2025 cases; brain: all splits and a sample of cases).

### 3. Training

<table>
  <tr><th width="120" align="left"><code>--task</code></th><th width="200" align="center">Translation</th><th width="316" align="center">Data</th><th width="200" align="center">L2 steps → total steps</th></tr>
  <tr><td align="left"><code>ct</code></td><td align="center">MRI → CT</td><td align="center">SynthRAD2023 Task 1, brain</td><td align="center">20k → 60k</td></tr>
  <tr><td align="left"><code>ct_pelvis</code></td><td align="center">MRI → CT</td><td align="center">SynthRAD2023 Task 1, pelvis</td><td align="center">5k → 15k</td></tr>
  <tr><td align="left"><code>ct_sr25</code></td><td align="center">MRI → CT</td><td align="center">SynthRAD2025 Task 1 (three regions)</td><td align="center">5k → 15k</td></tr>
  <tr><td align="left"><code>flair</code></td><td align="center">T1W → FLAIR</td><td align="center">MICCAI WMH 2017</td><td align="center">5k → 15k</td></tr>
  <tr><td align="left"><code>t1ce</code></td><td align="center">T1W → T1CE</td><td align="center">NTUH (in-house, not public)</td><td align="center">40k → 120k</td></tr>
</table>

```bash
bash run.sh --task ct --root /path/to/data_ct
```

This runs the mask, L2, W4 and prediction steps; finished steps are skipped. One step at a time:

```bash
python w4.py mask    --task ct --root DATA
python w4.py train   --task ct --stage l2 --root DATA
python w4.py train   --task ct --stage w4 --root DATA
```

Settings: `configs/<task>.yaml`.

### 4. Pretrained checkpoints

20 files (10.5 GB) on the [`checkpoints` release](https://github.com/NTUmdi-MIDL/W4/releases/tag/checkpoints), for the
four public data sets. NTUH checkpoints are not released.

<table>
  <tr><th width="238" align="left">Data set</th><th width="130" align="center">Med&#8209;DDPM</th><th width="210" align="center">VolDiT</th><th width="130" align="center">JiR</th><th width="130" align="center">W4</th></tr>
  <tr><td align="left">SynthRAD2023 brain</td><td align="center"><a href="https://github.com/NTUmdi-MIDL/W4/releases/download/checkpoints/sr23brain_MedDDPM.pt">637&nbsp;MB</a></td><td align="center"><a href="https://github.com/NTUmdi-MIDL/W4/releases/download/checkpoints/sr23brain_VolDiT_ae.pth">autoencoder,&nbsp;384&nbsp;MB</a><br><a href="https://github.com/NTUmdi-MIDL/W4/releases/download/checkpoints/sr23brain_VolDiT_dit.pth">DiT,&nbsp;530&nbsp;MB</a></td><td align="center"><a href="https://github.com/NTUmdi-MIDL/W4/releases/download/checkpoints/sr23brain_JiR.ckpt">423&nbsp;MB</a></td><td align="center"><a href="https://github.com/NTUmdi-MIDL/W4/releases/download/checkpoints/sr23brain_W4.pt">637&nbsp;MB</a></td></tr>
  <tr><td align="left">SynthRAD2023 pelvis</td><td align="center"><a href="https://github.com/NTUmdi-MIDL/W4/releases/download/checkpoints/sr23pelvis_MedDDPM.pt">637&nbsp;MB</a></td><td align="center"><a href="https://github.com/NTUmdi-MIDL/W4/releases/download/checkpoints/sr23pelvis_VolDiT_ae.pth">autoencoder,&nbsp;384&nbsp;MB</a><br><a href="https://github.com/NTUmdi-MIDL/W4/releases/download/checkpoints/sr23pelvis_VolDiT_dit.pth">DiT,&nbsp;535&nbsp;MB</a></td><td align="center"><a href="https://github.com/NTUmdi-MIDL/W4/releases/download/checkpoints/sr23pelvis_JiR.ckpt">423&nbsp;MB</a></td><td align="center"><a href="https://github.com/NTUmdi-MIDL/W4/releases/download/checkpoints/sr23pelvis_W4.pt">637&nbsp;MB</a></td></tr>
  <tr><td align="left">SynthRAD2025</td><td align="center"><a href="https://github.com/NTUmdi-MIDL/W4/releases/download/checkpoints/sr25_MedDDPM.pt">637&nbsp;MB</a></td><td align="center"><a href="https://github.com/NTUmdi-MIDL/W4/releases/download/checkpoints/sr25_VolDiT_ae.pth">autoencoder,&nbsp;384&nbsp;MB</a><br><a href="https://github.com/NTUmdi-MIDL/W4/releases/download/checkpoints/sr25_VolDiT_dit.pth">DiT,&nbsp;538&nbsp;MB</a></td><td align="center"><a href="https://github.com/NTUmdi-MIDL/W4/releases/download/checkpoints/sr25_JiR.ckpt">423&nbsp;MB</a></td><td align="center"><a href="https://github.com/NTUmdi-MIDL/W4/releases/download/checkpoints/sr25_W4.pt">637&nbsp;MB</a></td></tr>
  <tr><td align="left">MICCAI WMH 2017</td><td align="center"><a href="https://github.com/NTUmdi-MIDL/W4/releases/download/checkpoints/wmh_MedDDPM.pt">637&nbsp;MB</a></td><td align="center"><a href="https://github.com/NTUmdi-MIDL/W4/releases/download/checkpoints/wmh_VolDiT_ae.pth">autoencoder,&nbsp;384&nbsp;MB</a><br><a href="https://github.com/NTUmdi-MIDL/W4/releases/download/checkpoints/wmh_VolDiT_dit.pth">DiT,&nbsp;525&nbsp;MB</a></td><td align="center"><a href="https://github.com/NTUmdi-MIDL/W4/releases/download/checkpoints/wmh_JiR.ckpt">423&nbsp;MB</a></td><td align="center"><a href="https://github.com/NTUmdi-MIDL/W4/releases/download/checkpoints/wmh_W4.pt">637&nbsp;MB</a></td></tr>
</table>

- W4, Med-DDPM and VolDiT: final training step. JiR: lowest validation MSE.
- VolDiT needs both files.
- `w4.py` loads the EMA weights of a W4 checkpoint.

<details>
<summary>Notes on the baseline checkpoints</summary>

- The baselines were adapted to our tasks as described in Appendix B of the paper, so the Med-DDPM and VolDiT
  checkpoints need the adapted code; the original repositories (see [Baselines](#baselines)) cannot sample them
  unchanged; the adapted code is in [`baselines/`](baselines). Med-DDPM: sampling starts at t* = 225 from an isotonic source-to-target intensity mapping fitted on the
  training cases. VolDiT: CT-specific intensity handling removed, a 16-channel KL autoencoder instead of the VQ-GAN,
  the encoded source image concatenated to the DiT input, and endpoint fine-tuning of the final time step; latent
  scale factors are 5.018295 (SynthRAD2023 brain), 4.134309 (pelvis), 5.183186 (SynthRAD2025) and 4.197391 (WMH).
  JiR: the official implementation (commit `943cb55`) with `baselines/jir/jir.patch`, with per-case body crops padded
  to a multiple of 32 as input.

</details>

<details>
<summary>MD5 checksums</summary>

```
67589ad98929abb7e39f3ccdc9e293f2  sr23brain_MedDDPM.pt
b82236e8d4346c22fcb900055f307e8d  sr23brain_VolDiT_ae.pth
67b2185dd8343a82d11c45c39bd074d4  sr23brain_VolDiT_dit.pth
9c429664b5bfb6ac8f36a1ec75ad1d7f  sr23brain_JiR.ckpt
71715730d50067a6b67321e3ac927821  sr23brain_W4.pt
5415ca2406accd8ca3267130b9477d30  sr23pelvis_MedDDPM.pt
ce636fc31ba7d75bdafab59e3501b233  sr23pelvis_VolDiT_ae.pth
3f0490b04e55c8dca5868def95b82a1a  sr23pelvis_VolDiT_dit.pth
8ed562bfe0471ca3e79ede5c6a3f5177  sr23pelvis_JiR.ckpt
a1375bbd80e2a4d231815ef60d5b46f8  sr23pelvis_W4.pt
86bb9c00c48836492f8f1959a49006a1  sr25_MedDDPM.pt
dda7d6105ca0e088b96445366ebf4bac  sr25_VolDiT_ae.pth
3f40c7dcf3e2ff8e28189464c181ee06  sr25_VolDiT_dit.pth
c4e07a83f55d0e74be7feea578c30124  sr25_JiR.ckpt
d732b5412f7f6eefce67311c9903475a  sr25_W4.pt
fb451943eb338ed4f532d63f1426829b  wmh_MedDDPM.pt
a6872307513a6678c763b8c351962eb8  wmh_VolDiT_ae.pth
786605b3d7fa9aaddc8cd1ed0a35655f  wmh_VolDiT_dit.pth
fa0fdfe328a3e05abb32aec487d2e755  wmh_JiR.ckpt
48c35fbf9b4e460bff7bc3fad553c44a  wmh_W4.pt
```

</details>

### 5. Inference and evaluation

Predict the test cases with a checkpoint, then score them. [`evaluation/`](evaluation) computes the metrics of the paper
on the public data sets, with the same code for W4 and the baselines; definitions and commands are in
[`evaluation/README.md`](evaluation/README.md).

```bash
python w4.py predict --task ct --root /path/to/data_ct --ckpt /path/to/sr23brain_W4.pt \
    --splits test --name w4
python evaluation/synthrad_image.py --raw /path/to/SynthRAD2023/Task1/brain --root /path/to/data_ct \
    --pred_dir /path/to/data_ct/unified/aux/test/w4 --out results/sr23_brain_w4.csv
```

<table>
  <tr><th width="500" align="left">Metric</th><th width="338" align="left">Script</th></tr>
  <tr><td>SynthRAD MAE (HU), PSNR, SSIM (official SynthRAD2023 metrics)</td><td><code>synthrad_image.py</code></td></tr>
  <tr><td>WMH MAE, PSNR, SSIM, lesion MAE</td><td><code>wmh_image.py</code></td></tr>
  <tr><td>NTUH z-MAE, PSNR, MS-SSIM, enhancement MAE, proxy Dice</td><td><code>ntuh_metrics.py</code></td></tr>
  <tr><td>CT anatomical consistency: CTseg / TotalSegmentator Dice</td><td><code>ctseg_dice.py</code>, <code>ts_dice.py</code></td></tr>
  <tr><td>WMH lesion segmentation (official challenge metrics)</td><td><code>wmh_to_native.py</code>, <code>wmh_lesion.py</code></td></tr>
  <tr><td>FID, MMD² of Med3D features</td><td><code>med3d_features.py</code>, <code>fid_mmd.py</code></td></tr>
  <tr><td>Mean ± SD, paired Wilcoxon test against W4</td><td><code>stats.py</code></td></tr>
</table>

## Citation

The paper is under review at MIDL 2027.

```bibtex
@inproceedings{hung2027w4,
  title     = {Region-Weighted Full-Volume 3D Regression for Medical Image Translation
               Across Contrast, Modality, and Sequence},
  author    = {Hung, Shao-Yang and Chang, Chia Hsuan and Dorjsembe, Zolnamar and Xiao, Furen},
  booktitle = {Medical Imaging with Deep Learning (MIDL)},
  year      = {2027},
  note      = {Under review}
}
```

## Acknowledgements

The sample images of SynthRAD2023, SynthRAD2025 and the WMH Segmentation Challenge are shown under the CC BY-NC 4.0
licence of these data sets (Thummerer et al., *Medical Physics* 2023 and 2025; Kuijf et al., *IEEE TMI* 2019).
Claude (Anthropic) assisted with the organisation and documentation of this repository.
