"""T1W -> T1CE metrics used for the in-house NTUH data (the data are not public; provided for reference and for
applying the same metrics to other contrast-synthesis data).

All volumes of a case must share one grid. Inside the brain mask (HD-BET in the paper):
  z-scoring : the real T1CE, the T1W and every prediction are each z-scored by their own brain mean / SD
              (no statistic of the real T1CE is used for the prediction).
  z-MAE, PSNR, MS-SSIM : SynthRAD2025 image metrics (third_party/SynthRAD2025_metrics/image_metrics.py, unmodified)
              with the dynamic range set to [-3, 7] (instead of the CT range) and voxels outside the mask set to -3.
  Enhancement region (proxy) : brain voxels with the top 2 % positive residual of a least-squares fit
              real T1CE ~ a * T1W + b (computed from the real T1CE and the T1W only, shared by all methods).
  Enh. MAE   : MAE of the z-scored prediction inside that region.
  Proxy Dice : Dice between that region and the same top-2 % region computed from the prediction and the T1W.

Usage:
  python evaluation/ntuh_metrics.py --t1ce_dir REAL --t1w_dir T1W --mask_dir MASK --pred_dir PRED --out results/ntuh_w4.csv
Each folder holds <case>.nii.gz (mask: any value > 0 is brain).
"""
import argparse, glob, os, sys
from multiprocessing import Pool
import numpy as np, pandas as pd, SimpleITK as sitk
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "third_party", "SynthRAD2025_metrics"))
from image_metrics import ImageMetrics

rd = lambda p: sitk.GetArrayFromImage(sitk.ReadImage(str(p))).astype(np.float64)


class MRIImageMetrics(ImageMetrics):
    """SynthRAD2025 metrics with an MRI dynamic range; outside-mask voxels get the range minimum (not -1024)."""

    def __init__(self, dynamic_range):
        super().__init__(); self.dynamic_range = [float(dynamic_range[0]), float(dynamic_range[1])]

    def score_patient(self, gt_img, synthetic, mask):
        lo = self.dynamic_range[0]
        gt = np.where(mask == 0, lo, gt_img); pr = np.where(mask == 0, lo, synthetic)
        _, ms_ssim_masked = self.ms_ssim(gt, pr, mask)
        return {"mae": self.mae(gt, pr, mask), "psnr": self.psnr(gt, pr, mask, use_population_range=True),
                "ms_ssim": ms_ssim_masked}


def z(v, m):
    x = v[m > 0]
    return (v - x.mean()) / x.std()


def resid(y, w, m):
    x, t = w[m], y[m]
    a = np.cov(x, t, bias=True)[0, 1] / (x.var() + 1e-12); b = t.mean() - a * x.mean()
    return y - (a * w + b)


def top2(r, m):
    thr = np.percentile(r[m], 98.0)
    return m & (r >= thr) & (r > 0)


def one(arg):
    c, A = arg
    m = rd(f"{A.mask_dir}/{c}.nii.gz") > 0; mf = m.astype(np.float64)
    gz = z(rd(f"{A.t1ce_dir}/{c}.nii.gz"), m); wz = z(rd(f"{A.t1w_dir}/{c}.nii.gz"), m)
    pz = z(rd(f"{A.pred_dir}/{c}.nii.gz"), m)
    o = {"case": c, **{f"z_{k}": v for k, v in MRIImageMetrics([-3.0, 7.0]).score_patient(gz, pz, mf).items()}}
    roi = top2(resid(gz, wz, m), m); pr = top2(resid(pz, wz, m), m)
    o["enh_mae"] = float(np.abs(pz - gz)[roi].mean())
    o["proxy_dice"] = float(2 * (pr & roi).sum() / max(pr.sum() + roi.sum(), 1))
    return o


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("t1ce_dir", "t1w_dir", "mask_dir", "pred_dir", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--workers", type=int, default=8)
    A = ap.parse_args()
    cs = sorted(os.path.basename(p)[:-7] for p in glob.glob(f"{A.pred_dir}/*.nii.gz"))
    with Pool(A.workers) as p:
        o = pd.DataFrame(p.map(one, [(c, A) for c in cs]))
    os.makedirs(os.path.dirname(os.path.abspath(A.out)), exist_ok=True)
    o.to_csv(A.out, index=False)
    print(f"n={len(o)}", o.drop(columns="case").mean().round(4).to_dict(), "->", A.out)
