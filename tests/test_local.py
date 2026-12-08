"""Sanity checks that need no GPU and no data (torch on CPU is enough). Run: python tests/test_local.py
1. Enhancement mask: w4.enh_mask equals an independent reference implementation, also when that one works in
   another axis order (z, x, y) with the region dilated there.
2. Data loading (w4lib.data.Store on a small temporary data set): axis order, padding to a multiple of 16 with the
   right fill values, unpad / from_net round trip, and the T1CE cache order of prep/ntuh.py.
3. Configs: the resolved schedules are the ones reported in the paper.
4. Safety checks: each operation checks only the folders it reads (inference: source images of the requested splits),
   and wrong folder names stop with a clear message; W4 training refuses masks made with other settings or missing;
   an interrupted L2 -> W4 copy leaves no partial latest.pt; empty train / val lists and a bad sel_csv stop early; masks made with other settings or differing from the
   current rule are refused; predictions are reused only for cases recorded as written by the same checkpoint
   (also after an interrupted --overwrite); another checkpoint is refused unless --overwrite."""
import json, os, sys, tempfile
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import numpy as np
from scipy import ndimage
from w4 import enh_mask, enh_region, _mask_one, make_masks, _check_source, _write_source, check_masks, mask_settings
from w4lib import checkpoint
from w4lib import config
from w4lib.data import Store, unpad, from_net

rng = np.random.default_rng(0)
fails = 0


def check(name, ok):
    global fails
    print(("PASS " if ok else "FAIL ") + name)
    fails += not ok


# ---- 1. enhancement mask vs reference implementations --------------------------------------------------------------
def ref_dilated(w, t, brain):      # reference, arrays in (z, x, y) order, region = brain dilated by 5 voxels
    region = ndimage.binary_dilation(brain, iterations=5)
    x, y = w[region].astype(np.float64), t[region].astype(np.float64)
    k = np.cov(x, y, bias=True)[0, 1] / max(x.var(), 1e-8); b = y.mean() - k * x.mean()
    r = t - (k * w + b)
    return region & (r >= np.percentile(r[region], 98.0)) & (r > 0)


def ref_plain(c, y, reg, pct=98.0):   # reference, region = mask
    x, t = c[reg].astype(np.float64), y[reg].astype(np.float64)
    a = np.cov(x, t, bias=True)[0, 1] / max(x.var(), 1e-8); b = t.mean() - a * x.mean()
    r = y - (a * c + b)
    return reg & (r >= np.percentile(r[reg], pct)) & (r > 0)


X, Y, Z = 40, 36, 28
src = rng.uniform(-1, 1, (X, Y, Z)).astype(np.float16).astype(np.float32)
tgt = (0.7 * src + 0.1 * rng.normal(size=src.shape)).astype(np.float16).astype(np.float32)
tgt[10:14, 10:14, 8:12] += 0.8                                   # an "enhancing" blob
brain = np.zeros((X, Y, Z), bool); brain[6:34, 5:31, 4:24] = True
new = enh_mask(src, tgt, enh_region(brain, "mask_dilate5"))
old = ref_dilated(src.transpose(2, 0, 1), tgt.transpose(2, 0, 1), brain.transpose(2, 0, 1)).transpose(1, 2, 0)
check(f"enh mask == reference (dilate 5, other axis order)  [{int(new.sum())} voxels]", np.array_equal(new, old))
new2 = enh_mask(src, tgt, enh_region(brain, "mask"))
check(f"enh mask == reference (mask)  [{int(new2.sum())} voxels]", np.array_equal(new2, ref_plain(src, tgt, brain)))
check("blob is found", new2[10:14, 10:14, 8:12].mean() > 0.9)

# ---- 2. data loading through w4lib.data ---------------------------------------------------------------------------
def as_np(t):
    return t.numpy() if hasattr(t, "numpy") else np.asarray(t)


def make_data(root, shape=(30, 26, 20), cases=("A", "B")):
    os.makedirs(f"{root}/splits", exist_ok=True)
    rows = ["case,split"] + [f"{c},train" for c in cases] + ["V,val"]
    open(f"{root}/splits/split.csv", "w").write("\n".join(rows) + "\n")
    arrays = {}
    for c in cases + ("V",):
        sp = "val" if c == "V" else "train"
        for k in ("src", "tgt", "mask"):
            os.makedirs(f"{root}/prep/{sp}/{k}", exist_ok=True)
        s_ = rng.uniform(-1, 1, shape).astype(np.float16)
        t_ = (0.6 * s_ + 0.1 * rng.normal(size=shape)).astype(np.float16); t_[4:8, 4:8, 4:8] += 0.7
        m_ = np.zeros(shape, np.uint8); m_[2:-2, 2:-2, 2:-2] = 1
        for k, v in (("src", s_), ("tgt", t_), ("mask", m_)):
            np.save(f"{root}/prep/{sp}/{k}/{c}.npy", v)
        arrays[c] = (s_, t_, m_)
    return arrays


def cfg(root, *extra):
    return config.parse(argv=["--task", "ct", "--stage", "w4", "--root", root, "--work", f"{root}/work", "--src", "src",
                              "--tgt", "tgt", "--mask", "mask", "--split_csv", "splits/split.csv", *extra])


tmp = tempfile.mkdtemp()
arr = make_data(tmp)
S = Store(cfg(tmp))
s_, t_, m_ = arr["A"]
x = as_np(S.get("train", "src", "A")); mk = as_np(S.get("train", "mask", "A"))
check("loader: shape (1, z, x, y) padded to multiples of 16", x.shape == (1, 32, 32, 32) and mk.shape == (1, 32, 32, 32))
check("loader: values in (z, x, y) order", np.array_equal(x[0, :20, :30, :26], s_.astype(np.float32).transpose(2, 0, 1)))
check("loader: padding = -1 for images, 0 for masks", (x[0, 20:] == -1).all() and (mk[0, 20:] == 0).all())
check("loader: unpad(from_net(.)) round trip", np.array_equal(unpad(from_net(x[0]), S.shape("train", "A")), s_.astype(np.float32)))
tmp2 = tempfile.mkdtemp(); os.makedirs(f"{tmp2}/splits"); open(f"{tmp2}/splits/split.csv", "w").write("case,split\nN,train\n")
cache = rng.normal(size=(176, 192, 192)).astype(np.float16)     # cache order (z, x, y), prep/ntuh_cache.py
for k in ("src", "tgt", "mask"):
    os.makedirs(f"{tmp2}/prep/train/{k}")
np.save(f"{tmp2}/prep/train/src/N.npy", cache.transpose(1, 2, 0))                     # what prep/ntuh.py stores
np.save(f"{tmp2}/prep/train/tgt/N.npy", cache.transpose(1, 2, 0)); np.save(f"{tmp2}/prep/train/mask/N.npy", np.ones((192, 192, 176), np.uint8))
check("T1CE: loader returns the cached array unchanged (no padding)", np.array_equal(as_np(Store(cfg(tmp2)).get("train", "src", "N"))[0], cache.astype(np.float32)))
v = rng.normal(size=(192, 192, 176)).astype(np.float32)          # export: (x, y, z) -> SimpleITK (z, y, x)
check("T1CE export orientation", np.array_equal(v.transpose(2, 1, 0), v.transpose(2, 0, 1).transpose(0, 2, 1)))

# ---- 3. configs vs the original run scripts -----------------------------------------------------------------------
EXPECT = {   # (task, stage): (max_steps, decay_start, decay_steps, eval_every, init stage, seed)
    ("ct", "l2"): (20000, 0, 10000, 2000, "", 42),            
    ("ct", "w4"): (60000, 50000, 10000, 2000, "l2", 42),
    ("flair", "l2"): (5000, 0, 10000, 1000, "", 42),          
    ("flair", "w4"): (15000, 12000, 3000, 1000, "l2", 42),
    ("t1ce", "l2"): (40000, 0, 10000, 2000, "", None),        
    ("t1ce", "w4"): (120000, 100000, 20000, 2000, "l2", None),  
}
for (t, s), (ms, ds, dd, ee, init, seed) in EXPECT.items():
    a = config.parse(argv=["--task", t, "--stage", s, "--root", "/r"])
    got = (a.max_steps, a.decay_start, a.decay_steps, a.eval_every,
           os.path.basename(os.path.dirname(a.init_from)) if a.init_from else "", a.seed)
    same = (a.enh_lambda, a.lr, a.warmup, a.ema, a.clip) == (4.0, 1e-4, 1000, 0.999, 1.0)
    check(f"config {t:5s} {s:3s} {got}", got == (ms, ds, dd, ee, init, seed) and same)
a = config.parse(argv=["--task", "ct", "--stage", "w4", "--root", "/r", "--max_steps", "7", "--grad_ckpt", "true"])
check("command-line override", a.max_steps == 7 and a.grad_ckpt is True)
a = config.parse(argv=["--task", "t1ce", "--stage", "w4", "--root", "/r"])
check("T1CE-only settings", (a.enh_region, a.sel_csv, a.mae_region) == ("mask_dilate5", "splits/sel20.csv", "head"))
check("stages are l2, w4", config.STAGES == ("l2", "w4"))

# ---- 4. safety checks ----------------------------------------------------------------------------------------------
def stops(fn, *args):
    try:
        fn(*args)
    except SystemExit as e:
        return str(e)
    return ""


TRAIN_NEED = {"train": ("src", "tgt"), "val": ("src", "tgt", "mask")}
msg = stops(Store, cfg(tmp, "--src", "mr", "--tgt", "ct"), TRAIN_NEED)
check("wrong folder names stop with the names found", "mismatch" in msg and "'src'" in msg)
tmp3 = tempfile.mkdtemp(); os.makedirs(f"{tmp3}/splits"); os.makedirs(f"{tmp3}/prep/test/src")
open(f"{tmp3}/splits/split.csv", "w").write("case,split\nA,train\nV,val\nT,test\n")    # only test/src exists
check("inference data with only test/src is accepted for inference", stops(Store, cfg(tmp3), {"test": ("src",)}) == "")
check("the same data is refused for training", "mismatch" in stops(Store, cfg(tmp3), TRAIN_NEED))
msg = stops(Store, cfg(tmp, "--split_csv", "splits/other.csv"))
check("missing split file stops", "split file not found" in msg)
a = cfg(tmp); a.procs = 1
S = Store(a); out = S.aux_dir("train", "enh"); os.makedirs(out, exist_ok=True)
c, n, r, ok = _mask_one(S, a, out, "A")
check("mask written on first run", ok and os.path.exists(f"{out}/A.npy") and n > 0)
check("existing identical mask accepted", _mask_one(S, a, out, "A")[3])
np.save(f"{out}/A.npy", np.zeros_like(np.load(f"{out}/A.npy")))
check("existing mask that differs from the rule is reported", not _mask_one(S, a, out, "A")[3])
json.dump({"enh_region": "mask_dilate5"}, open(f"{out}/params.json", "w"))
check("masks made with other settings are refused", "was made with" in stops(make_masks, a))
np.save(f"{out}/A.npy", np.zeros(3)); np.save(f"{out}/B.npy", np.zeros(3))
json.dump(mask_settings(a), open(f"{out}/params.json", "w"))
check("W4 training: masks with the current settings accepted", stops(check_masks, a, S, ["A", "B"]) == "")
a_slash = cfg(tmp + os.sep)
check("W4 training: same root written with a trailing separator is the same setting", stops(check_masks, a_slash, S, ["A", "B"]) == "")
check("W4 training: changed enh_pct is refused", "enh_pct" in stops(check_masks, cfg(tmp, "--enh_pct", "97"), S, ["A", "B"]))
check("W4 training: changed enh_region is refused", "enh_region" in stops(check_masks, cfg(tmp, "--enh_region", "mask_dilate5"), S, ["A", "B"]))
os.remove(f"{out}/B.npy")
check("W4 training: a missing mask file is refused", "masks missing" in stops(check_masks, a, S, ["A", "B"]))
os.remove(f"{out}/params.json")
check("W4 training: no masks at all is refused", "no masks" in stops(check_masks, a, S, ["A", "B"]))
run = tempfile.mkdtemp(); src_state = os.path.join(run, "l2.pt"); open(src_state, "wb").write(b"x" * 1000)
a_ck = cfg(tmp, "--out", os.path.join(run, "w4"), "--init_from", src_state)
real_copy = checkpoint.shutil.copyfile
def broken_copy(src, dst):                                        # simulates an interrupted copy
    open(dst, "wb").write(b"x" * 10); raise KeyboardInterrupt
checkpoint.shutil.copyfile = broken_copy
try:
    checkpoint.prepare(a_ck)
except KeyboardInterrupt:
    pass
checkpoint.shutil.copyfile = real_copy
check("interrupted L2 -> W4 copy leaves no latest.pt", not os.path.exists(os.path.join(run, "w4", "latest.pt")))
lp = checkpoint.prepare(a_ck)
check("next run copies the full L2 state", os.path.getsize(lp) == 1000 and not os.path.exists(lp + ".tmp"))
from w4 import train


def write_csv(path, lines):
    open(path, "w").write("\n".join(lines) + "\n")


def sel(rows):
    write_csv(f"{tmp}/splits/sel.csv", ["case"] + rows)
    return stops(lambda: Store(cfg(tmp, "--sel_csv", "splits/sel.csv")).sel_cases())



check("sel_csv with validation cases only, each once: accepted", sel(["V"]) == "")
check("sel_csv with a duplicate case: refused", "duplicate" in sel(["V", "V"]))
check("sel_csv with a case outside val: refused", "not in the validation split" in sel(["V", "A"]))
check("sel_csv that does not exist: refused", "sel_csv not found" in stops(lambda: Store(cfg(tmp, "--sel_csv", "splits/none.csv")).sel_cases()))
tmp4 = tempfile.mkdtemp(); make_data(tmp4); write_csv(f"{tmp4}/splits/split.csv", ["case,split", "A,train", "B,train"])
check("training without validation cases stops before any training", "no validation cases" in stops(train, cfg(tmp4)))
write_csv(f"{tmp4}/splits/split.csv", ["case,split", "V,val"])
check("no training cases stops", "no training cases" in stops(train, cfg(tmp4)))
od = tempfile.mkdtemp()
src_a = {"checkpoint": "a.pt", "sha256": "aaa", "step": 1}; src_b = {"checkpoint": "b.pt", "sha256": "bbb", "step": 2}
done = _check_source(od, src_a, False)                          # first run with checkpoint a
for c in ("A", "B"):                                              # what predict() does per finished case
    np.save(f"{od}/{c}.npy", np.zeros(3)); done.add(c); _write_source(od, src_a, done)
check("same checkpoint: finished cases are reused", _check_source(od, src_a, False) == {"A", "B"})
check("another checkpoint without --overwrite is refused", "holds predictions from a.pt" in stops(_check_source, od, src_b, False))
done = _check_source(od, src_b, True)                             # --overwrite with checkpoint b ...
check("--overwrite starts with nothing reusable", done == set() and json.load(open(f"{od}/source.json"))["files"] == [])
done.add("A"); _write_source(od, src_b, done)                     # ... rewrites A, then is interrupted (B still from a)
done = _check_source(od, src_b, False)                            # next run with b, no --overwrite
check("after an interrupted --overwrite only the rewritten case is reused (B is recomputed)", done == {"A"})
check("the old checkpoint can no longer claim the folder", "holds predictions from b.pt" in stops(_check_source, od, src_a, False))

print("ALL PASS" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
