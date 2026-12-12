"""SynthRAD2023 brain: anatomical consistency of synthetic CT with CTseg (in-mask segmentation agreement).

On the original grid, the real CT and every synthetic CT get -1024 HU outside the provided mask and are segmented with
CTseg (https://github.com/WCHN/CTseg, v1.0.3 standalone: SPM12 r7771 + MATLAB Runtime, default atlas and settings).
Native-space tissue probabilities c1..c6 (GM, WM, CSF, bone, soft tissue, background) -> hard label = argmax.
Dice of GM, CSF, bone and soft tissue between the segmentation of the real CT and that of the synthetic CT, both
intersected with the mask; Mean = mean of the four. Empty in both -> NaN.
Because the reference is the segmentation of the real CT, there is no "real CT" row for this metric.

Usage:
  python evaluation/ctseg_dice.py --raw /path/to/SynthRAD2023/Task1/brain --root /path/to/data_ct \
      --pred w4 /path/to/data_ct/unified/aux/test/w4 [--pred NAME DIR ...] \
      --ctseg /path/to/ctseg_standalone --work work/ctseg --out_dir results
--ctseg holds the SPM12 standalone executable (spm12/spm12) and the MATLAB Runtime (mcr/R20*).
Segmentations are cached in --work/<case>/<name>/label.nii.gz; results go to <out_dir>/<name>_ctseg_dice.csv.
"""
import argparse, glob, os, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, nibabel as nib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import HU_LO, cases, load_pred, meta, paste_hu, parse_preds, raw_ct

ST = {"GM": 0, "CSF": 2, "Bone": 3, "ST": 4}


def ctseg(job):
    """(out_dir, image, ref nifti path, ctseg folder) -> label array (argmax of the native c1..c6)."""
    out, img, ref, B = job
    lab = f"{out}/label.nii.gz"
    if not os.path.exists(lab):
        mcr = glob.glob(f"{B}/mcr/R20*")[0]
        env = dict(os.environ, MCR_INHIBIT_CTF_LOCK="1", SPM_HTML_BROWSER="0", LD_LIBRARY_PATH=":".join(
            f"{mcr}/{p}" for p in ["runtime/glnxa64", "bin/glnxa64", "sys/os/glnxa64", "sys/opengl/lib/glnxa64",
                                   "extern/bin/glnxa64"]))
        os.makedirs(out, exist_ok=True)
        r = nib.load(ref); f = f"{out}/ct.nii"
        nib.save(nib.Nifti1Image(img, r.affine, r.header), f)
        p = subprocess.run([f"{B}/spm12/spm12", "eval", f"spm_CTseg('{f}','{out}',[true(6,1) false(6,2)],false)"],
                           env=env, capture_output=True, text=True)
        cs = [f"{out}/c{k}ct.nii" for k in range(1, 7)]
        if not all(os.path.exists(c) for c in cs):
            open(f"{out}/ctseg_error.log", "w").write(p.stdout[-5000:] + p.stderr[-5000:])
            return None
        P = np.stack([np.asanyarray(nib.load(c).dataobj).astype(np.float32) for c in cs], -1)
        assert P.shape[:3] == img.shape, (P.shape, img.shape)
        nib.save(nib.Nifti1Image(P.argmax(-1).astype(np.uint8), r.affine), lab)
        for c in cs + [f]:
            os.remove(c)
    return np.asanyarray(nib.load(lab).dataobj)


def dice(x, y, m, k):
    if x is None or y is None:
        return float("nan")
    p, q = (x == k) & m, (y == k) & m
    s = p.sum() + q.sum()
    return float("nan") if s == 0 else float(2 * (p & q).sum() / s)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True); ap.add_argument("--root", required=True)
    ap.add_argument("--pred", nargs=2, action="append", metavar=("NAME", "DIR"), required=True)
    ap.add_argument("--ctseg", required=True); ap.add_argument("--work", required=True); ap.add_argument("--out_dir", required=True)
    ap.add_argument("--split", default="test"); ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    preds = parse_preds(a.pred); cs = cases(a.root, a.split)
    jobs, keys, masks = [], [], {}
    for c in cs:
        g, m, _, _ = raw_ct(a.raw, c); masks[c] = m; mt = meta(a.root, a.split, c)
        ref = f"{a.raw}/{c}/ct.nii.gz"
        jobs.append((f"{a.work}/{c}/gt", np.where(m, g, HU_LO).astype(np.float32), ref, a.ctseg)); keys.append((c, "gt"))
        for n, d in preds.items():
            x = paste_hu(load_pred(d, c), mt, g.shape)
            jobs.append((f"{a.work}/{c}/{n}", np.where(m, x, HU_LO).astype(np.float32), ref, a.ctseg)); keys.append((c, n))
    with ProcessPoolExecutor(a.workers) as ex:
        labs = dict(zip(keys, ex.map(ctseg, jobs)))
    os.makedirs(a.out_dir, exist_ok=True)
    import csv
    for n in preds:
        rows = []
        for c in cs:
            d = {s: dice(labs[(c, "gt")], labs[(c, n)], masks[c], k) for s, k in ST.items()}
            d["Mean"] = float(np.nanmean(list(d.values())))
            rows.append({"case": c, **d})
        with open(f"{a.out_dir}/{n}_ctseg_dice.csv", "w", newline="") as f:
            w = csv.DictWriter(f, ["case", *ST, "Mean"]); w.writeheader(); w.writerows(rows)
        A = np.array([[r[s] for s in [*ST, "Mean"]] for r in rows], float)
        print(n, {s: "%.3f (n=%d)" % (np.nanmean(A[:, i]), np.isfinite(A[:, i]).sum()) for i, s in enumerate([*ST, "Mean"])})
