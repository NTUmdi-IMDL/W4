"""SynthRAD image metrics (MAE, PSNR, SSIM in HU) for MRI -> CT, as in the paper.

The functions below are the official SynthRAD2023 image metrics
(https://github.com/SynthRAD2023/metrics, image_metrics.py), unchanged except that the mask array is passed to ssim():
  MAE   inside the mask, no clipping;
  PSNR  CT and prediction clipped to [-1024, 3000] HU, data range 4024, voxels inside the mask;
  SSIM  clipped, outside mask = -1024, shifted by +1024, data range 4024, skimage defaults (7-voxel uniform window),
        mean of the SSIM map over the mask after cropping 3 voxels from every border.
Scored on the ORIGINAL image grid against the original (unclipped) CT and the provided mask: the prediction (crop grid,
[-1, 1]) is mapped to HU (v * 2012 + 988) and pasted into an array filled with -1024 HU.

Usage:
  python evaluation/synthrad_image.py --raw /path/to/SynthRAD2023/Task1/brain --root /path/to/data_ct \
      --pred_dir /path/to/data_ct/unified/aux/test/w4 --split test --out results/sr23_brain_w4.csv
SynthRAD2025: --raw /path/to/synthRAD2025_Task1_Train/Task1 (case folders under HN/, TH/, AB/).
"""
import argparse, os, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from skimage.util.arraycrop import crop
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import HU_LO, HU_HI, cases, crop_slices, load_pred, meta, paste_hu, raw_ct

DR = (HU_LO, HU_HI)


def mae(gt, pred, mask):
    mask = np.where(mask > 0, 1., 0.)
    return float(np.sum(np.abs(gt * mask - pred * mask)) / mask.sum())


def psnr(gt, pred, mask):
    mask = np.where(mask > 0, 1., 0.)
    gt, pred = np.clip(gt, *DR), np.clip(pred, *DR)
    return float(peak_signal_noise_ratio(gt[mask == 1], pred[mask == 1], data_range=DR[1] - DR[0]))


def ssim(gt, pred, mask):
    gt, pred = np.clip(gt, *DR), np.clip(pred, *DR)
    mask = np.where(mask > 0, 1., 0.)
    gt = np.where(mask == 0, DR[0], gt) - DR[0]
    pred = np.where(mask == 0, DR[0], pred) - DR[0]
    _, smap = structural_similarity(gt, pred, data_range=DR[1] - DR[0], full=True)
    return float(crop(smap, 3)[crop(mask, 3).astype(bool)].mean(dtype=np.float64))


def one(arg):
    raw, root, split, pred_dir, c = arg
    mt = meta(root, split, c)
    gt, m, _, _ = raw_ct(raw, c)
    assert gt.shape == tuple(mt["orig_shape"]), c
    inside = np.zeros_like(m)
    inside[crop_slices(mt)] = True
    assert not (m & ~inside).any(), f"{c}: mask voxels outside the crop"
    v = load_pred(pred_dir, c, [b - a for a, b in zip(mt["crop_lo"], mt["crop_hi"])])
    pred = paste_hu(v, mt, gt.shape)
    return {"case": c, "region": c[1:3] if len(c) == 7 else "", "mae": mae(gt, pred, m), "psnr": psnr(gt, pred, m),
            "ssim": ssim(gt, pred, m)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True, help="official data folder (original CT and mask)")
    ap.add_argument("--root", required=True, help="preprocessed data root (prep/<split>/meta)")
    ap.add_argument("--pred_dir", required=True, help="folder with <case>.npy predictions on the crop grid")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    with Pool(a.workers) as p:
        rows = p.map(one, [(a.raw, a.root, a.split, a.pred_dir, c) for c in cases(a.root, a.split)])
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"n={len(df)}  MAE {df.mae.mean():.2f} HU  PSNR {df.psnr.mean():.3f} dB  SSIM {df.ssim.mean():.4f}  -> {a.out}")
    if (df.region != "").any():
        print(df.groupby("region")[["mae", "psnr", "ssim"]].mean().round(4).to_string())
