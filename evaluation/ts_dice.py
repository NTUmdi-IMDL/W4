"""SynthRAD2023 pelvis and SynthRAD2025: anatomical consistency of synthetic CT with TotalSegmentator.

On the original grid, the real CT and every synthetic CT get -1024 HU outside the provided mask and are segmented with
TotalSegmentator 2.18.0 (normal mode). Dice between the segmentation of the real CT and that of the synthetic CT,
both intersected with the mask ("in-mask segmentation agreement"); empty in both -> NaN (excluded and counted).
Left/right parts and vertebral levels are merged into one label per structure:
  pelvis: left hip, right hip, sacrum, urinary bladder (task total)
  HN    : mandible (craniofacial_structures), cervical spine C1-C7 (total), parotid glands (head_glands_cavities)
  TH    : lungs (5 lobes), heart, thoracic spine T1-T12 (total)
  AB    : liver, kidneys, lumbar spine L1-L5 (total)
In the paper, pelvis ran TotalSegmentator on the GPU and SynthRAD2025 on the CPU (--device cpu); both settings are kept.
Because the reference is the segmentation of the real CT, there is no "real CT" row for this metric.

Usage:
  python evaluation/ts_dice.py --dataset pelvis --raw /path/to/SynthRAD2023/Task1/pelvis --root /path/to/data_pelvis \
      --pred w4 /path/to/pred/w4 [--pred NAME DIR ...] --work work/ts_pelvis --out_dir results
  python evaluation/ts_dice.py --dataset sr25 --raw /path/to/synthRAD2025_Task1_Train/Task1 --root /path/to/data_sr25 ...
Results: <out_dir>/<name>_ts_dice_<region>.csv (region = pelvis, HN, TH or AB).
"""
import argparse, csv, os, subprocess, sys
from multiprocessing import Pool
import numpy as np, nibabel as nib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import HU_LO, cases, load_pred, meta, paste_hu, parse_preds, raw_ct

V = lambda p, a, b: [f"vertebrae_{p}{i}" for i in range(a, b + 1)]
LUNG = ["lung_upper_lobe_left", "lung_lower_lobe_left", "lung_upper_lobe_right", "lung_middle_lobe_right",
        "lung_lower_lobe_right"]
STRUCT = {"pelvis": {s: ("total", [s]) for s in ["hip_left", "hip_right", "sacrum", "urinary_bladder"]},
          "HN": {"mandible": ("craniofacial_structures", ["mandible"]), "cervical_spine": ("total", V("C", 1, 7)),
                 "parotid": ("head_glands_cavities", ["parotid_gland_left", "parotid_gland_right"])},
          "TH": {"lung": ("total", LUNG), "heart": ("total", ["heart"]), "thoracic_spine": ("total", V("T", 1, 12))},
          "AB": {"liver": ("total", ["liver"]), "kidney": ("total", ["kidney_left", "kidney_right"]),
                 "lumbar_spine": ("total", V("L", 1, 5))}}
DEVICE = {"pelvis": [], "sr25": ["--device", "cpu", "--nr_thr_resamp", "2", "--nr_thr_saving", "2"]}


def tasks(reg):
    t = {}
    for name, (task, labs) in STRUCT[reg].items():
        t.setdefault(task, []).extend(labs)
    return t


def run_ts(ts, f, out, reg, dev):
    for task, labs in tasks(reg).items():
        d = f"{out}/{task}"
        if os.path.exists(f"{d}/.done"):
            continue
        cmd = [ts, "-i", f, "-o", d, *dev]
        cmd += ["--roi_subset", *labs] if task == "total" else ["--task", task]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"TotalSegmentator {task} {f}: {r.stderr[-800:]}")
        open(f"{d}/.done", "w").close()


def load(out, reg, shape):
    res = {}
    for name, (task, labs) in STRUCT[reg].items():
        m = np.zeros(shape, bool); found = False
        for l in labs:
            p = f"{out}/{task}/{l}.nii.gz"
            if os.path.exists(p):
                m |= np.asanyarray(nib.load(p).dataobj) > 0; found = True
        res[name] = m if found else None
    return res


def dice(a, b, m):
    if a is None or b is None:
        return float("nan")
    a, b = a & m, b & m
    s = a.sum() + b.sum()
    return float("nan") if s == 0 else float(2 * (a & b).sum() / s)


def one(arg):
    c, A, preds = arg
    reg = "pelvis" if A.dataset == "pelvis" else c[1:3]
    g, m, aff, hdr = raw_ct(A.raw, c); mt = meta(A.root, A.split, c)
    assert g.shape == tuple(mt["orig_shape"]), c
    out = {}
    for n in ["gt"] + list(preds):
        d = f"{A.work}/{c}/{n}"; os.makedirs(d, exist_ok=True)
        x = g if n == "gt" else paste_hu(load_pred(preds[n], c, [b - a for a, b in zip(mt["crop_lo"], mt["crop_hi"])]), mt, g.shape)
        f = f"{d}/in.nii.gz"
        nib.save(nib.Nifti1Image(np.where(m, x, HU_LO).astype(np.float32), aff, hdr), f)
        run_ts(A.ts, f, d, reg, DEVICE[A.dataset]); os.remove(f)
        out[n] = load(d, reg, g.shape)
    rows = {n: {"case": c, "region": reg, **{s: dice(out["gt"][s], out[n][s], m) for s in STRUCT[reg]}} for n in preds}
    print(c, reg, "done", flush=True)
    return reg, rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["pelvis", "sr25"], required=True)
    ap.add_argument("--raw", required=True); ap.add_argument("--root", required=True)
    ap.add_argument("--pred", nargs=2, action="append", metavar=("NAME", "DIR"), required=True)
    ap.add_argument("--ts", default="TotalSegmentator", help="TotalSegmentator executable")
    ap.add_argument("--work", required=True); ap.add_argument("--out_dir", required=True)
    ap.add_argument("--split", default="test"); ap.add_argument("--workers", type=int, default=1)
    A = ap.parse_args(); preds = parse_preds(A.pred)
    with Pool(A.workers) as pool:
        res = pool.map(one, [(c, A, preds) for c in cases(A.root, A.split)])
    os.makedirs(A.out_dir, exist_ok=True)
    for n in preds:
        for reg in sorted({r for r, _ in res}):
            rr = [rows[n] for r, rows in res if r == reg]; ks = list(STRUCT[reg])
            with open(f"{A.out_dir}/{n}_ts_dice_{reg}.csv", "w", newline="") as f:
                w = csv.DictWriter(f, ["case", "region"] + ks); w.writeheader(); w.writerows(rr)
            X = np.array([[r[k] for k in ks] for r in rr], float)
            print(n, reg, {k: "%.3f (n=%d)" % (np.nanmean(X[:, i]), np.isfinite(X[:, i]).sum()) for i, k in enumerate(ks)})
