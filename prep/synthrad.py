"""SynthRAD2023 Task 1 brain (MR -> CT): center-stratified 80/10/10 split (seed 42) and preprocessing into the standard
layout of w4lib/data.py (src = MR, tgt = CT, mask = provided body mask).
- All cases are 1 x 1 x 1 mm, and MR, CT and mask share shape and affine, so no resampling is done (asserted per case).
- Crop: provided-mask bounding box + 4 voxel margin (clipped to the image). Stored at variable size; padding to a
  multiple of 16 is done at load time.
- CT: clip [-1024, 3000] HU -> [-1, 1].  MR: per-case P0.5-P99.5 inside the mask -> [-1, 1].  Outside the mask -> -1.
Usage: python prep/synthrad.py <SynthRAD2023 Task1 brain dir (1B* case folders)> <data_root>"""
import sys, os, json, numpy as np, nibabel as nib, pandas as pd
from multiprocessing import Pool

ROOT, OUT = sys.argv[1], sys.argv[2]
CT_LO, CT_HI, MARGIN = -1024.0, 3000.0, 4


def split(cases):
    rows = []
    for c in sorted(set(x[2] for x in cases)):
        cc = sorted(x for x in cases if x[2] == c)
        p = np.random.RandomState(42).permutation(len(cc))
        n = len(cc); ntr, nva = int(round(.8 * n)), int(round(.1 * n))
        for k, i in enumerate(p):
            rows.append({"case": cc[i], "center": c,
                         "split": "train" if k < ntr else "val" if k < ntr + nva else "test"})
    return pd.DataFrame(rows).sort_values("case").reset_index(drop=True)


def prep(args):
    case, sp = args
    d = os.path.join(ROOT, case)
    ims = {k: nib.load(f"{d}/{k}.nii.gz") for k in ("mr", "ct", "mask")}
    for im in ims.values():
        assert np.allclose(im.header.get_zooms()[:3], 1.0), case
    shapes = {k: tuple(im.shape[:3]) for k, im in ims.items()}
    assert len(set(shapes.values())) == 1, f"{case}: MR / CT / mask shapes differ {shapes}"
    for k in ("ct", "mask"):
        assert np.allclose(ims[k].affine, ims["mr"].affine, atol=1e-3), f"{case}: {k} affine differs from MR"
    mr = np.asanyarray(ims["mr"].dataobj).astype(np.float32)
    ct = np.asanyarray(ims["ct"].dataobj).astype(np.float32)
    m = np.asanyarray(ims["mask"].dataobj) > 0
    i = np.argwhere(m)
    lo = np.maximum(i.min(0) - MARGIN, 0); hi = np.minimum(i.max(0) + 1 + MARGIN, m.shape)
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    mr, ct, m = mr[sl], ct[sl], m[sl]
    ctn = (np.clip(ct, CT_LO, CT_HI) - CT_LO) / (CT_HI - CT_LO) * 2 - 1
    p0, p1 = np.percentile(mr[m], [0.5, 99.5])
    mrn = np.clip((mr - p0) / max(p1 - p0, 1e-6), 0, 1) * 2 - 1
    ctn[~m] = -1; mrn[~m] = -1
    od = os.path.join(OUT, "prep", sp)
    for k, a in (("src", mrn.astype(np.float16)), ("tgt", ctn.astype(np.float16)), ("mask", m.astype(np.uint8))):
        os.makedirs(f"{od}/{k}", exist_ok=True); np.save(f"{od}/{k}/{case}.npy", a)
    meta = {"case": case, "split": sp, "orig_shape": list(map(int, ims["mr"].shape)), "crop_lo": lo.tolist(),
            "crop_hi": hi.tolist(), "affine": ims["mr"].affine.tolist(), "mr_p005": float(p0), "mr_p995": float(p1)}
    os.makedirs(f"{od}/meta", exist_ok=True)
    json.dump(meta, open(f"{od}/meta/{case}.json", "w"))
    return {"case": case, "split": sp, **{f"crop_{a}": int(hi[j] - lo[j]) for j, a in enumerate("xyz")}}


if __name__ == "__main__":
    cases = sorted(c for c in os.listdir(ROOT) if c.startswith("1B"))
    df = split(cases)
    os.makedirs(os.path.join(OUT, "splits"), exist_ok=True); os.makedirs(os.path.join(OUT, "stats"), exist_ok=True)
    df.to_csv(os.path.join(OUT, "splits", "split.csv"), index=False)
    print(pd.crosstab(df.center, df.split))
    with Pool(16) as p:
        sz = pd.DataFrame(p.map(prep, list(zip(df.case, df.split))))
    sz.to_csv(os.path.join(OUT, "stats", "crop_sizes.csv"), index=False)
    c = sz[["crop_x", "crop_y", "crop_z"]]
    print(c.agg(["mean", "median", lambda s: s.quantile(.95), "max"]).round(1).to_string())
    print("voxels(M) mean", round((c.prod(1) / 1e6).mean(), 2), "max", round((c.prod(1) / 1e6).max(), 2))
    for cv in ((224, 256, 224), (240, 256, 240), (256, 272, 256), (288, 288, 272)):
        print("canvas", cv, "cases exceeding:", int((c.values > np.array(cv)).any(1).sum()),
              "by split", sz[(c.values > np.array(cv)).any(1)].split.value_counts().to_dict())
