"""Shared helpers for the evaluation scripts.

Layout (written by prep/*.py):
  <root>/prep/<split>/{src,tgt,mask}/<case>.npy   crop grid, intensities in [-1, 1]
  <root>/prep/<split>/meta/<case>.json            orig_shape, crop_lo, crop_hi (and, for WMH, the native-grid fields)
A prediction folder holds one <case>.npy per case on the same crop grid and scale as tgt, e.g.
  <root>/unified/aux/<split>/<name>/<case>.npy    (what `python w4.py predict` writes)
"""
import glob, json, os
import numpy as np

HU_LO, HU_HI = -1024.0, 3000.0          # CT window of prep/synthrad.py: HU = v * 2012 + 988 for v in [-1, 1]


def cases(root, split):
    """All cases that have a meta file in <root>/prep/<split>/meta."""
    return sorted(os.path.basename(p)[:-5] for p in glob.glob(f"{root}/prep/{split}/meta/*.json"))


def meta(root, split, case):
    return json.load(open(f"{root}/prep/{split}/meta/{case}.json"))


def crop_slices(m):
    return tuple(slice(a, b) for a, b in zip(m["crop_lo"], m["crop_hi"]))


def load_pred(pred_dir, case, shape=None):
    v = np.load(f"{pred_dir}/{case}.npy").astype(np.float32)
    if shape is not None:
        assert v.shape == tuple(shape), (case, v.shape, shape)
    return v


def to_hu(v):
    return np.clip(v, -1, 1) * 2012.0 + 988.0


def raw_ct(raw, case):
    """Original CT (HU) and mask on the original grid, (x, y, z) order, plus a NIfTI affine and header (None for .mha).
    SynthRAD2023: <raw>/<case>/{ct,mask}.nii.gz, <raw> = .../Task1/brain or .../Task1/pelvis.
    SynthRAD2025: <raw>/<region>/<case>/{ct,mask}.mha, <raw> = .../Task1, region = case[1:3] (HN, TH, AB)."""
    if os.path.exists(f"{raw}/{case}/ct.nii.gz"):
        import nibabel as nib
        ct = nib.load(f"{raw}/{case}/ct.nii.gz")
        m = np.asanyarray(nib.load(f"{raw}/{case}/mask.nii.gz").dataobj) > 0
        return np.asanyarray(ct.dataobj).astype(np.float32), m, ct.affine, ct.header
    import SimpleITK as sitk
    rd = lambda k: sitk.ReadImage(f"{raw}/{case[1:3]}/{case}/{k}.mha")
    ct = rd("ct")
    g = sitk.GetArrayFromImage(ct).transpose(2, 1, 0).astype(np.float32)       # (z, y, x) -> (x, y, z)
    m = sitk.GetArrayFromImage(rd("mask")).transpose(2, 1, 0) > 0
    aff = np.eye(4)
    aff[:3, :3] = np.array(ct.GetDirection()).reshape(3, 3) * np.array(ct.GetSpacing())
    aff[:3, 3] = ct.GetOrigin()
    return g, m, np.diag([-1, -1, 1, 1]) @ aff, None                             # LPS -> RAS


def paste_hu(v, m, shape):
    """Prediction on the crop grid ([-1, 1]) -> HU on the original grid, -1024 HU outside the crop."""
    out = np.full(shape, HU_LO, np.float32)
    out[crop_slices(m)] = to_hu(v)
    return out


def parse_preds(items):
    """--pred NAME DIR (repeatable) -> dict NAME: DIR."""
    return {n: d for n, d in items}
