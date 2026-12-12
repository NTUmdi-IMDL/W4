"""FID and MMD^2 between the Med3D features of real and synthetic test volumes (paper appendix, Table "FID and MMD^2").

FID (Heusel et al., 2017): Frechet distance between Gaussian fits of the real and synthetic features,
  |mu_r - mu_s|^2 + tr(S_r) + tr(S_s) - 2 tr((S_r S_s)^(1/2)).
  With fewer cases than feature dimensions (2048) the covariances are rank-deficient, and a general matrix square root
  of S_r S_s is numerically unstable (results change with the BLAS library). We therefore use the exact identity
  tr((S_r S_s)^(1/2)) = ||A B^T||_* / (n - 1), where A and B are the centred feature matrices and ||.||_* is the
  nuclear norm (sum of singular values).
MMD^2 (Gretton et al., 2012): Gaussian kernel k(a, b) = exp(-|a - b|^2 / (2 sigma^2)), sigma = median pairwise
  distance of the pooled real and synthetic features. Real and synthetic volumes are paired by case, so we use the
  paired unbiased U-statistic: mean over i != j of k(r_i, r_j) + k(s_i, s_j) - k(r_i, s_j) - k(s_i, r_j)
  (same-case terms are also excluded from the cross term).
Uncertainty: SD over 1000 bootstrap resamples of the cases (with replacement; sigma recomputed on every resample).
The point estimates are deterministic; the bootstrap SD changes slightly with --seed.
In the paper both values are reported x 10^3, and SynthRAD2025 pools its three regions (52 cases).

Usage:
  python evaluation/fid_mmd.py results/feat_sr23_brain.npz --out results/fid_mmd_sr23_brain.csv
"""
import argparse, os
import numpy as np, pandas as pd
from scipy.spatial.distance import cdist, pdist


def fid(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64); n = len(a)
    A, B = a - a.mean(0), b - b.mean(0)
    tr_sqrt = np.linalg.svd(A @ B.T, compute_uv=False).sum() / (n - 1)
    return float(((a.mean(0) - b.mean(0)) ** 2).sum() + ((A ** 2).sum() + (B ** 2).sum()) / (n - 1) - 2 * tr_sqrt)


def mmd2(x, y):
    x, y = x.astype(np.float64), y.astype(np.float64); n = len(x)
    sigma = np.median(pdist(np.vstack([x, y])))
    k = lambda a, b: np.exp(-cdist(a, b, "sqeuclidean") / (2 * sigma ** 2))
    h = k(x, x) + k(y, y) - k(x, y) - k(y, x)
    np.fill_diagonal(h, 0)
    return float(h.sum() / (n * (n - 1)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("features", help=".npz from med3d_features.py")
    ap.add_argument("--real", default="Real"); ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = np.load(a.features); R = d[a.real]; n = len(R)
    rows = []
    for m in [k for k in d.files if k not in (a.real, "cases", "region")]:
        S = d[m]; assert S.shape == R.shape, m
        rng = np.random.default_rng(a.seed); bf, bm = [], []
        for _ in range(a.boot):
            i = rng.integers(0, n, n); bf.append(fid(R[i], S[i])); bm.append(mmd2(R[i], S[i]))
        rows.append({"method": m, "n": n, "fid": fid(R, S), "fid_sd": np.std(bf, ddof=1),
                     "mmd2": mmd2(R, S), "mmd2_sd": np.std(bm, ddof=1)})
    o = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    o.to_csv(a.out, index=False)
    s = o.copy(); s[["fid", "fid_sd", "mmd2", "mmd2_sd"]] *= 1e3
    print("x 10^3\n" + s.round(2).to_string(index=False))
