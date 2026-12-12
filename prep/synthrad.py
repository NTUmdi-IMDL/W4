"""SynthRAD MR -> CT: stratified 80/10/10 split (seed 42) and preprocessing into the standard layout of w4lib/data.py
(src = MR, tgt = CT, mask = provided body mask). Three datasets (--dataset, default brain):
- brain  : SynthRAD2023 Task 1 brain (1B* case folders, <case>/{mr,ct,mask}.nii.gz). All cases are 1 x 1 x 1 mm (asserted).
           Split stratified by centre (case[2], e.g. 1BA001 -> A).
- pelvis : SynthRAD2023 Task 1 pelvis (1P* case folders, same file names). Native 1 x 1 x 2.5 mm spacing is kept (no
           resampling); only MR / CT / mask spacing and affine must agree. Split stratified by centre (case[2]).
- sr25   : SynthRAD2025 Task 1 (AB/, HN/, TH/ subfolders, <region>/<case>/{mr,ct,mask}.mha, read with SimpleITK; arrays
           transposed (z,y,x) -> (x,y,z) to match the nibabel axis order). Native 1 x 1 x 3 mm spacing is kept; MR / CT /
           mask size, spacing, direction and origin must agree. Split stratified by region + centre (case[1:4], e.g.
           1ABA005 -> ABA); meta also stores "region".
Common to all three (no resampling; MR, CT and mask share shape and affine, asserted per case):
- Crop: provided-mask bounding box + 4 voxel margin (clipped to the image). Stored at variable size; padding to a
  multiple of 16 is done at load time.
- CT: clip [-1024, 3000] HU -> [-1, 1].  MR: per-case P0.5-P99.5 inside the mask -> [-1, 1].  Outside the mask -> -1.
- Split: within each stratum, cases sorted by id, numpy RandomState(42).permutation, first round(0.8 n) train, next
  round(0.1 n) val, rest test.
Usage: python prep/synthrad.py <SynthRAD2023 Task1 brain dir (1B* case folders)> <data_root>
       python prep/synthrad.py --dataset pelvis <SynthRAD2023 Task1 pelvis dir (1P* case folders)> <data_root>
       python prep/synthrad.py --dataset sr25 <SynthRAD2025 Task1 dir (AB/ HN/ TH/ subfolders)> <data_root>"""
import os, json, argparse, numpy as np, nibabel as nib, pandas as pd
from multiprocessing import Pool

_ap = argparse.ArgumentParser()
_ap.add_argument("--dataset", choices=("brain", "pelvis", "sr25"), default="brain")
_ap.add_argument("root"); _ap.add_argument("out")
_a = _ap.parse_args()
DATASET, ROOT, OUT = _a.dataset, _a.root, _a.out
CT_LO, CT_HI, MARGIN = -1024.0, 3000.0, 4
REGIONS = ("AB", "HN", "TH")   # SynthRAD2025 Task 1 region subfolders


def stratum(case):
    return case[1:4] if DATASET == "sr25" else case[2]


def split(cases):
    rows = []
    for c in sorted(set(stratum(x) for x in cases)):
        cc = sorted(x for x in cases if stratum(x) == c)
        p = np.random.RandomState(42).permutation(len(cc))
        n = len(cc); ntr, nva = int(round(.8 * n)), int(round(.1 * n))
        for k, i in enumerate(p):
            rows.append({"case": cc[i], "center": c,
                         "split": "train" if k < ntr else "val" if k < ntr + nva else "test"})
    return pd.DataFrame(rows).sort_values("case").reset_index(drop=True)


def load_nii(case):
    d = os.path.join(ROOT, case)
    ims = {k: nib.load(f"{d}/{k}.nii.gz") for k in ("mr", "ct", "mask")}
    if DATASET == "brain":
        for im in ims.values():
            assert np.allclose(im.header.get_zooms()[:3], 1.0), case
    else:   # pelvis: native spacing kept (1 x 1 x 2.5 mm); only require MR / CT / mask to agree
        z0 = ims["mr"].header.get_zooms()[:3]
        for im in ims.values():
            assert np.allclose(im.header.get_zooms()[:3], z0) and np.allclose(im.affine, ims["mr"].affine), case
    shapes = {k: tuple(im.shape[:3]) for k, im in ims.items()}
    assert len(set(shapes.values())) == 1, f"{case}: MR / CT / mask shapes differ {shapes}"
    for k in ("ct", "mask"):
        assert np.allclose(ims[k].affine, ims["mr"].affine, atol=1e-3), f"{case}: {k} affine differs from MR"
    mr = np.asanyarray(ims["mr"].dataobj).astype(np.float32)
    ct = np.asanyarray(ims["ct"].dataobj).astype(np.float32)
    m = np.asanyarray(ims["mask"].dataobj) > 0
    return mr, ct, m, list(map(int, ims["mr"].shape)), ims["mr"].affine.tolist()


def load_sr25(case):
    import SimpleITK as sitk
    d = os.path.join(ROOT, case[1:3], case)
    ims = {k: sitk.ReadImage(f"{d}/{k}.mha") for k in ("mr", "ct", "mask")}
    g = lambda im: np.concatenate([np.ravel(v) for v in (im.GetSize(), im.GetSpacing(), im.GetDirection(), im.GetOrigin())])
    for im in ims.values():   # native 1 x 1 x 3 mm kept; require MR / CT / mask geometry to agree
        assert np.allclose(g(im), g(ims["mr"])), case
    arr = lambda k: sitk.GetArrayFromImage(ims[k]).transpose(2, 1, 0)   # (z,y,x) -> (x,y,z)
    mr, ct = arr("mr").astype(np.float32), arr("ct").astype(np.float32)
    m = arr("mask") > 0
    sp, org = ims["mr"].GetSpacing(), ims["mr"].GetOrigin()
    affine = np.array(ims["mr"].GetDirection()).reshape(3, 3) * np.array(sp)
    affine = np.vstack([np.hstack([affine, np.array(org)[:, None]]), [0, 0, 0, 1]])
    return mr, ct, m, list(map(int, ims["mr"].GetSize())), affine.tolist()


def prep(args):
    case, sp = args
    if DATASET == "sr25":
        mr, ct, m, orig_shape, affine = load_sr25(case)
    else:
        mr, ct, m, orig_shape, affine = load_nii(case)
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
    meta = {"case": case, "split": sp, "orig_shape": orig_shape, "crop_lo": lo.tolist(), "crop_hi": hi.tolist(),
            "affine": affine}
    if DATASET == "sr25":
        meta["region"] = case[1:3]
    meta.update({"mr_p005": float(p0), "mr_p995": float(p1)})
    os.makedirs(f"{od}/meta", exist_ok=True)
    json.dump(meta, open(f"{od}/meta/{case}.json", "w"))
    return {"case": case, "split": sp, **{f"crop_{a}": int(hi[j] - lo[j]) for j, a in enumerate("xyz")}}


if __name__ == "__main__":
    if DATASET == "sr25":
        cases = sorted(c for r in REGIONS for c in os.listdir(os.path.join(ROOT, r)) if c.startswith("1" + r))
    else:
        cases = sorted(c for c in os.listdir(ROOT) if c.startswith("1B" if DATASET == "brain" else "1P"))
    df = split(cases)
    if DATASET == "sr25":
        df["region"] = df.case.str[1:3]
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
