# Third-party files (unmodified copies)

| File | Source | Licence |
|---|---|---|
| `HA-GAN/resnet3D.py` | [batmanlab/HA-GAN](https://github.com/batmanlab/HA-GAN) `evaluation/resnet3D.py`, commit `6b4612d` | MIT (`HA-GAN/LICENSE`) |
| `SynthRAD2025_metrics/image_metrics.py` | [SynthRAD2025/metrics](https://github.com/SynthRAD2025/metrics) `functions/image_metrics.py`, commit `0beef65` | GPL-3.0 (same as this repository) |

`resnet3D.py` is the 3D ResNet of MedicalNet (Med3D) as used by HA-GAN's FID code; its backbone is identical to
[Tencent/MedicalNet](https://github.com/Tencent/MedicalNet) `models/resnet.py` (only the segmentation head differs, and we replace it).
