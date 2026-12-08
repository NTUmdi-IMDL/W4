"""T1w -> T1CE in-house data, step 1 of 2: cache registered, normalised NIfTI pairs as .npy (176, 192, 192) in network
order (nib array (192, 192, 176) -> transpose(2, 0, 1)). Step 2 is prep/ntuh.py.
Input: <src_root>/<split>/{t1w,t1ce}/<case>.nii.gz, already registered to a 192 x 192 x 176 grid and scaled to [-1, 1].

dtype: float16 (default) is what the reported models were TRAINED on. The reported validation / test predictions were
made from float32 inputs (--dtype float32). Use a separate <cache_root> per dtype: an existing file of the other dtype
is an error, never silently reused.
Usage: python prep/ntuh_cache.py <cache_root> <split> <workers> <src_root> [--dtype float16|float32]
       (existing files of the requested dtype are skipped)"""
import os, sys
from multiprocessing import Pool
import numpy as np, nibabel as nib

args = sys.argv[1:]
DTYPE = "float16"
if "--dtype" in args:
    i = args.index("--dtype")
    if i + 1 >= len(args):
        raise SystemExit(__doc__)
    DTYPE = args[i + 1]; del args[i:i + 2]
if len(args) != 4 or DTYPE not in ("float16", "float32"):
    raise SystemExit(__doc__)
out_root, split, workers, SRC = args[0], args[1], int(args[2]), args[3]
DT = np.dtype(DTYPE)


def one(c):
    ok = True
    for m in ("t1w", "t1ce"):
        p = f"{out_root}/{split}/{m}/{c}.npy"
        if os.path.exists(p):
            have = np.load(p, mmap_mode="r").dtype
            if have != DT:
                raise ValueError(f"{p} is {have}, requested {DTYPE}: use another <cache_root> for this dtype")
            continue
        v = nib.load(f"{SRC}/{split}/{m}/{c}.nii.gz").get_fdata(dtype=np.float32).transpose(2, 0, 1)
        ok &= v.shape == (176, 192, 192) and bool(np.isfinite(v).all())
        np.save(p + ".tmp.npy", v.astype(DT)); os.replace(p + ".tmp.npy", p)
    return c, ok


if __name__ == "__main__":
    for m in ("t1w", "t1ce"):
        os.makedirs(f"{out_root}/{split}/{m}", exist_ok=True)
    cases = sorted(f[:-7] for f in os.listdir(f"{SRC}/{split}/t1ce") if f.endswith(".nii.gz"))
    bad = []
    with Pool(workers) as p:
        for k, (c, ok) in enumerate(p.imap_unordered(one, cases), 1):
            if not ok: bad.append(c)
            if k % 200 == 0 or k == len(cases): print(f"{split} {k}/{len(cases)}", flush=True)
    print("CACHE_DONE", split, DTYPE, len(cases), "bad", bad, flush=True)
