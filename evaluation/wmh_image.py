"""WMH image metrics for T1W -> FLAIR, as in the paper.

On the preprocessing grid (1 mm in-plane, crop around the T1-derived head mask), FLAIR in P95 units:
x = (v + 1) / 2 * 3 for v in [-1, 1] (data range 3). Inside the head mask:
  MAE, PSNR = 10 log10(3^2 / MSE),
  SSIM = skimage 3D SSIM (Gaussian window, sigma 1.5, population covariance, data range 3) computed with
         outside-mask voxels set to 0, averaged over the mask,
  lesion MAE = MAE over the WMH voxels (label 1).

Usage:
  python evaluation/wmh_image.py --root /path/to/data_flair --pred_dir /path/to/data_flair/unified/aux/test/w4 \
      --split test --out results/wmh_w4.csv
"""
import argparse, os, sys
import numpy as np, pandas as pd
from skimage.metrics import structural_similarity
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import cases, load_pred


def one(root, split, pred_dir, c):
    L = lambda k: np.load(f"{root}/prep/{split}/{k}/{c}.npy")
    y = (L("tgt").astype(np.float32) + 1) / 2 * 3
    m = L("mask") > 0
    w = L("wmh") == 1
    x = (np.clip(load_pred(pred_dir, c, y.shape), -1, 1) + 1) / 2 * 3
    x0, y0 = np.where(m, x, 0), np.where(m, y, 0)
    d = np.abs(x - y)
    mse = float(((x - y) ** 2)[m].mean())
    _, S = structural_similarity(y0, x0, data_range=3.0, gaussian_weights=True, sigma=1.5, use_sample_covariance=False,
                                 full=True)
    return {"case": c, "mae": float(d[m].mean()), "psnr": float(10 * np.log10(9.0 / mse)), "ssim": float(S[m].mean()),
            "lesion_mae": float(d[w].mean()) if w.any() else np.nan, "lesion_vox": int(w.sum())}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="preprocessed WMH root (prep/<split>/{tgt,mask,wmh})")
    ap.add_argument("--pred_dir", required=True, help="folder with <case>.npy predictions on the crop grid")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    o = pd.DataFrame([one(a.root, a.split, a.pred_dir, c) for c in cases(a.root, a.split)])
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    o.to_csv(a.out, index=False)
    print(f"n={len(o)}", o[["mae", "psnr", "ssim", "lesion_mae"]].mean().round(4).to_dict(), "->", a.out)
