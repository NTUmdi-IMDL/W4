"""Standard data layout shared by every task (written by prep/<dataset>.py):

  <root>/splits/split.csv                      columns: case, split (train / val / test)
  <root>/prep/<split>/<src|tgt>/<case>.npy     float16 (or float32) in [-1, 1], nibabel (x, y, z) order, background -1;
                                               read as float32 either way
  <root>/prep/<split>/<mask>/<case>.npy        uint8 region mask (z-score, HF loss, evaluation)
  <root>/<work>/aux/<split>/<name>/<case>.npy  derived arrays: enh (training mask M), w4 predictions
  <root>/<work>/runs/<stage>/                   checkpoints and logs   (work = "unified" by default)

The folder names of src / tgt / mask can be changed in the config (keys src, tgt, mask). Each volume is padded at the END of every axis to a multiple of 16 and returned as (1, z, x, y)."""
import os
import numpy as np, pandas as pd, torch

MULT = 16
PREP = ("src", "tgt", "mask")


def padded_shape(shape):
    return tuple(-(-s // MULT) * MULT for s in shape)


def pad(a, fill):
    out = np.full(padded_shape(a.shape), fill, a.dtype)
    out[:a.shape[0], :a.shape[1], :a.shape[2]] = a
    return out


def unpad(v, shape):
    return v[:shape[0], :shape[1], :shape[2]]


def to_net(a):      # (x, y, z) -> (1, z, x, y) tensor
    return torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1)))[None]


def from_net(t):    # (z, x, y) -> (x, y, z)
    return np.asarray(t).transpose(1, 2, 0)


class Store:
    """File access for one task. cfg: the namespace from w4lib.config.parse."""

    def __init__(self, cfg, need=None):
        """need: {split: (keys...)} = the prep folders the calling operation reads, e.g. {"test": ("src",)} for
        inference. Only those are checked (splits without cases in the split file are skipped)."""
        self.c = cfg
        csv = os.path.join(cfg.root, cfg.split_csv)
        if not os.path.exists(csv):
            raise SystemExit(f"split file not found: {csv}. Check --root / --split_csv "
                             f"(configs/<task>.local.yaml may still name another data set).")
        self.df = pd.read_csv(csv)
        self.check_layout(need or {})

    def check_layout(self, need):
        """Stop early, with the folder names actually present, if a folder the operation reads does not exist."""
        c, missing = self.c, []
        present = set(self.df.split)
        for sp, keys in need.items():
            if sp not in present:
                continue
            for key in keys:
                if not os.path.isdir(os.path.join(c.root, "prep", sp, getattr(c, key))):
                    missing.append((sp, key, getattr(c, key)))
        if missing:
            sp = missing[0][0]
            d = os.path.join(c.root, "prep", sp)
            found = sorted(os.listdir(d)) if os.path.isdir(d) else []
            raise SystemExit(f"data layout mismatch under {c.root}: " + ", ".join(f"{s}/{k}='{v}'" for s, k, v in missing)
                             + f" not found; prep/{sp}/ contains {found}. Set --src / --tgt / --mask (and --split_csv) "
                             "to these names; configs/<task>.local.yaml may still hold the names of another data set.")

    def cases(self, split):
        return sorted(self.df[self.df.split == split].case)

    def sel_cases(self):
        """Cases that choose best.pt: sel_csv if set (each case once, all of them validation cases), else all val."""
        if not self.c.sel_csv:
            return self.cases("val")
        p = os.path.join(self.c.root, self.c.sel_csv)
        if not os.path.exists(p):
            raise SystemExit(f"sel_csv not found: {p}")
        sel = list(pd.read_csv(p).case)
        dup = sorted({c for c in sel if sel.count(c) > 1})
        outside = sorted(set(sel) - set(self.cases("val")))
        if dup or outside:
            raise SystemExit(f"{p}: " + (f"duplicate cases {dup[:5]} " if dup else "")
                             + (f"cases not in the validation split {outside[:5]}" if outside else "").strip())
        return sorted(sel)

    def path(self, split, key, case):
        if key in PREP:
            return os.path.join(self.c.root, "prep", split, getattr(self.c, key), case + ".npy")
        return os.path.join(self.c.work, "aux", split, key, case + ".npy")

    def aux_dir(self, split, name):
        return os.path.join(self.c.work, "aux", split, name)

    def raw(self, split, key, case):
        """Unpadded array in (x, y, z); mask / enh as bool."""
        a = np.load(self.path(split, key, case))
        if a.dtype in (np.uint8, np.bool_):
            return a.astype(bool)
        return a.astype(np.float32)

    def shape(self, split, case):
        return np.load(self.path(split, "src", case), mmap_mode="r").shape

    def get(self, split, key, case):
        """Padded network tensor (1, z, x, y), float32 (masks 0 / 1)."""
        a = self.raw(split, key, case)
        fill = 0.0 if a.dtype == bool else -1.0
        return to_net(pad(a.astype(np.float32), fill))


class Volumes(torch.utils.data.Dataset):
    """Returns a list of padded tensors, one per key, for each case."""

    def __init__(self, store, split, keys, cases=None):
        self.s, self.split, self.keys = store, split, tuple(keys)
        self.cases = cases if cases is not None else store.cases(split)

    def __len__(self):
        return len(self.cases)

    def __getitem__(self, i):
        return [self.s.get(self.split, k, self.cases[i]) for k in self.keys]
