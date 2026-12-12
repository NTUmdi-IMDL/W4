"""Build the JiR training cache from the W4 preprocessing.

Input:  <root>/prep/<split>/{src,tgt}/<case>.npy written by prep/synthrad.py or prep/wmh.py (per-case body crop,
        nibabel axis order (x, y, z), float16 in [-1, 1], background -1).
Steps:  (x, y, z) -> (z, y, x) (JiR loader order, so RandFlipd(spatial_axis=2) is a left-right flip);
        centre-pad every axis to a multiple of 32 with -1 (background; the 6-stage JiR U-Net halves the size 5 times);
        linear map (v + 1) / 2 -> [0, 1]. No resampling and no per-volume min-max, so predictions map back to the
        prep scale (CT in HU, FLAIR in P95 units) exactly.
Output: <out>/<split>/{input,target}/<case>.npy (float32) for split = train, val, and <out>/pad.json
        {case: [shape_zyx, pad_lo_zyx]}. Use <out> as DATA_ROOT for JiR training. Test cases are not cached;
        predict_jir.py builds its input on the fly with the same function.

Usage:  python jir_cache.py --root /path/to/data_ct --out /path/to/jir_cache/sr23brain [--workers 16]
"""
import argparse
import json
import os
from functools import partial
from multiprocessing import Pool

import numpy as np


def to_padded01(a):
    """prep volume (x, y, z) in [-1, 1] -> padded (z, y, x) float32 in [0, 1], plus [shape_zyx, pad_lo_zyx]."""
    a = a.astype(np.float32).transpose(2, 1, 0)
    P = [int(np.ceil(s / 32) * 32) for s in a.shape]
    lo = [(p - s) // 2 for p, s in zip(P, a.shape)]
    out = np.full(P, -1.0, np.float32)
    out[lo[0]:lo[0] + a.shape[0], lo[1]:lo[1] + a.shape[1], lo[2]:lo[2] + a.shape[2]] = a
    return (out + 1) / 2, [list(a.shape), lo]


def one(arg, root, out):
    sp, c = arg
    meta = None
    for src, dst in (("src", "input"), ("tgt", "target")):
        v, m = to_padded01(np.load(f"{root}/prep/{sp}/{src}/{c}.npy"))
        if meta is None:
            meta = m
        assert meta == m, (c, "src/tgt shape mismatch")
        assert np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1, c
        p = f"{out}/{sp}/{dst}/{c}.npy"
        np.save(p + ".tmp.npy", v)
        os.replace(p + ".tmp.npy", p)
    return c, meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="data root that holds prep/<split>/{src,tgt}")
    ap.add_argument("--out", required=True, help="cache folder for one task (DATA_ROOT for JiR)")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    jobs = []
    for sp in ("train", "val"):
        for d in ("input", "target"):
            os.makedirs(f"{a.out}/{sp}/{d}", exist_ok=True)
        jobs += [(sp, f[:-4]) for f in sorted(os.listdir(f"{a.root}/prep/{sp}/tgt")) if f.endswith(".npy")]
    pad = {}
    with Pool(a.workers) as p:
        for k, (c, m) in enumerate(p.imap_unordered(partial(one, root=a.root, out=a.out), jobs), 1):
            pad[c] = m
            if k % 50 == 0 or k == len(jobs):
                print(f"{k}/{len(jobs)}", flush=True)
    json.dump(pad, open(f"{a.out}/pad.json", "w"))
    print("CACHE_DONE", len(jobs), flush=True)


if __name__ == "__main__":
    main()
