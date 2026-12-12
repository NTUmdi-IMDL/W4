"""Step 1 of VolDiT training: the upstream training and encoding scripts read NIfTI through MONAI, so every case's source
and target crop is padded to the data set's canvas (centred, background -1, float32, identity affine) and written to
<work>/nii/<split>/{src,tgt}/<case>.nii.gz, together with the id lists
  <work>/ae_train.csv, ae_val.csv   (column image: all source images of the split, then all target images; one
                                     autoencoder for both modalities)
  <work>/pairs_<split>.csv          (case, src, tgt)
Usage: python prepare.py --dataset sr23brain --root DATA_ROOT --work WORK_DIR [--workers 16]"""
import argparse, os
from multiprocessing import Pool
import numpy as np, nibabel as nib, pandas as pd
from common import DATASETS, cases, pad_canvas

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", choices=sorted(DATASETS), required=True)
ap.add_argument("--root", required=True); ap.add_argument("--work", required=True)
ap.add_argument("--workers", type=int, default=16)
a = ap.parse_args()
CANVAS = DATASETS[a.dataset]["canvas"]


def one(job):
    sp, c = job
    out = {"case": c}
    for k in ("src", "tgt"):
        v = pad_canvas(np.load(f"{a.root}/prep/{sp}/{k}/{c}.npy").astype(np.float32), CANVAS)
        p = os.path.abspath(f"{a.work}/nii/{sp}/{k}/{c}.nii.gz"); os.makedirs(os.path.dirname(p), exist_ok=True)
        nib.save(nib.Nifti1Image(v, np.eye(4)), p); out[k] = p
    return sp, out


if __name__ == "__main__":
    jobs = [(sp, c) for sp in ("train", "val", "test") for c in cases(a.root, sp)]
    with Pool(a.workers) as p:
        res = p.map(one, jobs)
    for sp in ("train", "val", "test"):
        rows = [r for s, r in res if s == sp]
        pd.DataFrame(rows).to_csv(f"{a.work}/pairs_{sp}.csv", index=False)
        if sp in ("train", "val"):
            pd.DataFrame({"image": [r["src"] for r in rows] + [r["tgt"] for r in rows]}).to_csv(f"{a.work}/ae_{sp}.csv", index=False)
    print("PREPARE_DONE", {sp: sum(s == sp for s, _ in res) for sp in ("train", "val", "test")})
