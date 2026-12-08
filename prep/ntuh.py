"""T1w -> T1CE in-house data, step 2 of 2: convert the cache of prep/ntuh_cache.py and the brain masks (HD-BET) into the
standard layout of w4lib/data.py. No resampling or renormalisation: src / tgt are the cached arrays (176, 192, 192)
= (z, x, y), transposed back to the nibabel (x, y, z) order, so w4lib/data.to_net returns the cached array unchanged
(192 and 176 are multiples of 16: the padding is a no-op). Masks are read as nib arrays (x, y, z) > 0.
--dtype must match the cache (prep/ntuh_cache.py --dtype): float16 for training, float32 for the reported inference.
w4lib/data.py reads both as float32.

  <out>/prep/<split>/{src,tgt,mask}/<case>.npy, <out>/prep/val/lesion/<case>.npy (where a lesion mask exists; evaluation only)
  <out>/splits/split.csv, <out>/splits/sel20.csv

sel20 (checkpoint-selection cases): copy an existing list (--sel20) or draw it from the validation cases not listed in
--exclude (random.Random(7).sample(..., 20)).
Usage: python prep/ntuh.py --cache CACHE --out DATA_ROOT --brain '<dir>/{split}/{case}_mask.nii.gz'
         (--sel20 CSV | --exclude CSV) [--lesion '<dir>/{case}.nii.gz'] [--splits train,val] [--dtype float16|float32]

python prep/ntuh.py --export_from <out>/unified/aux/val/w4 --export_to DIR : paste outputs into the 224^3 evaluation grid
(background -1; offsets X0, Y0, Z0 below) for evaluation in the original image grid."""
import argparse, os, random
from multiprocessing import Pool
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--cache", default="")
ap.add_argument("--out", default="")
ap.add_argument("--splits", default="train,val")
ap.add_argument("--brain", default="", help="brain-mask path template with {split} and {case}")
ap.add_argument("--lesion", default="", help="optional lesion-mask path template ({case}, {split}); evaluation only")
ap.add_argument("--sel20", default="")
ap.add_argument("--exclude", default="", help="CSV of validation cases kept out of the selection subset")
ap.add_argument("--dtype", default="float16", choices=("float16", "float32"),
                help="dtype of the cache: float16 = training inputs, float32 = inputs of the reported predictions")
ap.add_argument("--procs", type=int, default=8)
ap.add_argument("--export_from", default="")
ap.add_argument("--export_to", default="")
a = ap.parse_args()
X0, Y0, Z0, NX, NY, NZ, G = 18, 16, 48, 192, 192, 176, 224     # position of the 192 x 192 x 176 grid in the 224^3 image


def nii(p):
    import nibabel as nib
    return np.asanyarray(nib.load(os.path.expanduser(p)).dataobj) > 0


def one(job):
    split, c = job
    od = f"{a.out}/prep/{split}"
    for k, src in (("src", "t1w"), ("tgt", "t1ce")):
        v = np.load(f"{a.cache}/{split}/{src}/{c}.npy")
        assert v.shape == (NZ, NX, NY) and v.dtype == np.dtype(a.dtype), (c, v.shape, v.dtype, "expected", a.dtype)
        np.save(f"{od}/{k}/{c}.npy", v.transpose(1, 2, 0))
    m = nii(a.brain.format(split=split, case=c))
    assert m.shape == (NX, NY, NZ), (c, m.shape)
    np.save(f"{od}/mask/{c}.npy", m.astype(np.uint8))
    lp = os.path.expanduser(a.lesion.format(split=split, case=c)) if a.lesion else ""
    has_les = bool(lp) and split != "train" and os.path.exists(lp)
    if has_les:
        np.save(f"{od}/lesion/{c}.npy", nii(lp).astype(np.uint8))
    return c, split, int(m.sum()), has_les


def export():
    import SimpleITK as sitk
    os.makedirs(a.export_to, exist_ok=True)
    for f in sorted(os.listdir(a.export_from)):
        if not f.endswith(".npy"):
            continue
        v = np.load(f"{a.export_from}/{f}").astype(np.float32)          # (x, y, z)
        out = np.full((G, G, G), -1.0, np.float32)
        out[Z0:Z0 + NZ, Y0:Y0 + NY, X0:X0 + NX] = v.transpose(2, 1, 0)  # SimpleITK array order (z, y, x)
        im = sitk.GetImageFromArray(out); im.SetSpacing([1.0] * 3)
        sitk.WriteImage(im, f"{a.export_to}/{f[:-4]}.nii.gz")
    print("EXPORT_DONE", a.export_to, flush=True)


if __name__ == "__main__":
    if a.export_from:
        export(); raise SystemExit
    if not (a.cache and a.out and a.brain and (a.sel20 or a.exclude)):
        raise SystemExit("--cache, --out, --brain and one of --sel20 / --exclude are required")
    jobs = []
    for sp in a.splits.split(","):
        for k in ("src", "tgt", "mask", "lesion"):
            os.makedirs(f"{a.out}/prep/{sp}/{k}", exist_ok=True)
        jobs += [(sp, f[:-4]) for f in sorted(os.listdir(f"{a.cache}/{sp}/t1ce")) if f.endswith(".npy")]
    with Pool(a.procs) as p:
        res = p.map(one, jobs)
    os.makedirs(f"{a.out}/splits", exist_ok=True)
    df = pd.DataFrame(res, columns=["case", "split", "mask_vox", "lesion"])
    df[["case", "split"]].to_csv(f"{a.out}/splits/split.csv", index=False)
    if a.sel20:
        sel = sorted(pd.read_csv(os.path.expanduser(a.sel20)).case)
    else:
        excl = set(pd.read_csv(a.exclude).case)
        rest = [c for c in sorted(df[df.split == "val"].case) if c not in excl]
        sel = sorted(random.Random(7).sample(rest, 20))
    assert set(sel) <= set(df[df.split == "val"].case), "sel20 cases missing from val"
    pd.DataFrame({"case": sel}).to_csv(f"{a.out}/splits/sel20.csv", index=False)
    print(df.groupby("split").agg(n=("case", "size"), lesion=("lesion", "sum"), mask_vox_min=("mask_vox", "min")))
    print("NTUH_PREP_DONE", len(df), "sel20", len(sel), flush=True)
