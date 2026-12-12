"""Fit the isotonic (monotone non-decreasing) source -> target intensity map used as the diffusion start, on the
TRAINING cases only.
Sampling: 20000 random in-mask voxels per training case (numpy default_rng(42), cases in sorted order). The voxels are
grouped into 512 source-quantile bins; the bin means of the target are made non-decreasing with the pool-adjacent-violators
algorithm (weighted by bin counts). Output JSON {x: bin source means, y: fitted target values, ...}, both in the [-1, 1]
prep scale; sample.py applies it by linear interpolation, constant outside the range, clipped to [-1, 1].
Deterministic: rerunning on the same prep data gives the same file (iso/*.json are the maps used in the paper).
Usage: python baselines/meddpm/fit_iso.py --root <data_root> --out iso.json"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from meddpm_core import list_cases

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True, help="data root with prep/train/{src,tgt,mask}")
ap.add_argument("--out", required=True)
ap.add_argument("--src", default="src"); ap.add_argument("--tgt", default="tgt"); ap.add_argument("--mask", default="mask")
a = ap.parse_args()

P = os.path.join(a.root, "prep", "train")
cs = list_cases(a.root, "train", a.src)
rng = np.random.default_rng(42); X = []; Y = []
for c in cs:
    m = np.load(f"{P}/{a.mask}/{c}.npy") > 0; idx = np.flatnonzero(m)
    s = rng.choice(idx, size=min(20000, idx.size), replace=False)
    X.append(np.load(f"{P}/{a.src}/{c}.npy").ravel()[s].astype(np.float64))
    Y.append(np.load(f"{P}/{a.tgt}/{c}.npy").ravel()[s].astype(np.float64))
X = np.concatenate(X); Y = np.concatenate(Y)
edges = np.unique(np.quantile(X, np.linspace(0, 1, 513)))
b = np.clip(np.searchsorted(edges, X, side="right") - 1, 0, len(edges) - 2)
n = np.bincount(b, minlength=len(edges) - 1).astype(float); keep = n > 0
xm = np.bincount(b, X, len(edges) - 1)[keep] / n[keep]; ym = np.bincount(b, Y, len(edges) - 1)[keep] / n[keep]; w = n[keep]
# pool-adjacent-violators (non-decreasing)
v, ww, cnt = [], [], []
for yi, wi in zip(ym, w):
    v.append(yi); ww.append(wi); cnt.append(1)
    while len(v) > 1 and v[-2] > v[-1]:
        tw = ww[-2] + ww[-1]; v[-2] = (v[-2] * ww[-2] + v[-1] * ww[-1]) / tw; ww[-2] = tw; cnt[-2] += cnt[-1]
        v.pop(); ww.pop(); cnt.pop()
yf = np.repeat(v, cnt)
p_iso = np.interp(X, xm, yf)
print(f"{len(cs)} training cases, {X.size} voxels, {len(xm)} bins; in-mask MAE of the map on these voxels "
      f"{np.abs(p_iso - Y).mean():.4f} ([-1, 1] scale)")
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
json.dump({"x": xm.tolist(), "y": yf.tolist(), "n_cases": len(cs), "vox_per_case": 20000, "bins": 512}, open(a.out, "w"))
print("wrote", a.out)
