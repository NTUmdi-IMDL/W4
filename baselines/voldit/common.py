"""Shared settings of the VolDiT baseline (data layout of the W4 repository, see prep/*.py).

Data: <root>/prep/<split>/{src,tgt,mask}/<case>.npy (crop grid, nibabel (x, y, z) order, [-1, 1], background -1) and
<root>/prep/<split>/meta/<case>.json. VolDiT works on a fixed canvas per data set: every case is padded (centred,
background -1) to CANVAS, encoded by the KL autoencoder to a latent of CANVAS / 8, and the prediction is cut back to
the crop grid with the same centred offsets.
"""
import glob, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

# canvas (x, y, z), last DiT epoch used for the endpoint fine-tuning, fine-tuning updates and checkpoints,
# batch size of the latent encoding (only affects floating-point rounding)
DATASETS = {
    "sr23brain":  dict(canvas=(288, 288, 272), dit_epoch=2049, ft_updates=30000, ft_save="10000,20000,30000", enc_bs=4),
    "sr23pelvis": dict(canvas=(576, 384, 160), dit_epoch=1029, ft_updates=15000, ft_save="5000,10000,15000", enc_bs=1),
    "sr25":       dict(canvas=(560, 464, 160), dit_epoch=359,  ft_updates=15000, ft_save="5000,10000,15000", enc_bs=1),
    "wmh":        dict(canvas=(256, 256, 112), dit_epoch=2649, ft_updates=15000, ft_save="5000,10000,15000", enc_bs=1),
}


def config_paths(ds):
    return f"{HERE}/configs/{ds}_ae.yaml", f"{HERE}/configs/{ds}_dit.yaml"


def add_voldit_to_path(voldit_dir):
    """voldit_dir: a clone of Cardio-AI/voldit at 76c7063 with voldit.patch applied (or $VOLDIT_DIR)."""
    voldit_dir = voldit_dir or os.environ.get("VOLDIT_DIR", "")
    if not os.path.isfile(os.path.join(voldit_dir, "src", "models", "vqvae.py")):
        sys.exit("set --voldit or VOLDIT_DIR to the patched VolDiT clone (see baselines/voldit/README.md)")
    sys.path.insert(0, os.path.abspath(voldit_dir))


def cases(root, split):
    """All cases of a split, sorted (the order also fixes the noise drawn for each case at inference)."""
    return sorted(os.path.basename(p)[:-5] for p in glob.glob(f"{root}/prep/{split}/meta/*.json"))


def pad_canvas(a, canvas, fill=-1.0):
    out = np.full(canvas, fill, a.dtype)
    lo = [(C - s) // 2 for C, s in zip(canvas, a.shape)]
    assert all(l >= 0 for l in lo), f"crop {a.shape} larger than canvas {canvas}"
    out[lo[0]:lo[0] + a.shape[0], lo[1]:lo[1] + a.shape[1], lo[2]:lo[2] + a.shape[2]] = a
    return out


def cut_canvas(v, shape):
    lo = [(C - s) // 2 for C, s in zip(v.shape, shape)]
    return v[lo[0]:lo[0] + shape[0], lo[1]:lo[1] + shape[1], lo[2]:lo[2] + shape[2]]
