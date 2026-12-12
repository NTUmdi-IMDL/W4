"""Sample the Med-DDPM baseline (EMA weights) as in the paper: start at t* = 225 (of T = 250) from the isotonic map of the
source, x_225 = q_sample(iso(src), 225), then 226 ancestral DDPM steps (225 ... 0), clamp to [-1, 1].
Each case is sampled at its own size (padded at the end to a multiple of 16) and written as <out>/<case>.npy (float16,
crop grid, [-1, 1]) for evaluation/.
FP32: no autocast, TF32 off (as used for every prediction in the paper).
--bg_fix: the start image is set to -1 outside the mask (used for WMH only; for SynthRAD the map is applied everywhere).
Noise: torch.manual_seed(--seed) ONCE per run, then the cases of the split are processed in sorted order, so the noise of a
case depends on the cases before it. --cases samples only the listed cases but still advances the random generator over
the skipped ones (same draws, no network), so any subset reproduces the predictions of a full run.
Usage: python baselines/meddpm/sample.py --root <data_root> --ckpt sr23brain_MedDDPM.pt --iso baselines/meddpm/iso/sr23brain.json
       --split test --out <pred_dir> [--bg_fix] [--cases A,B]"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
from meddpm_core import Volumes, build_model, list_cases, load_iso, iso_map, unpad, from_net

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True, help="data root with prep/<split>/{src,mask} (tgt optional, for the printed MAE)")
ap.add_argument("--ckpt", required=True)
ap.add_argument("--iso", required=True, help="isotonic map JSON (fit_iso.py)")
ap.add_argument("--split", default="test")
ap.add_argument("--out", required=True)
ap.add_argument("--tstart", type=int, default=225, help="start step t*; >= 249 = start from pure noise")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--bg_fix", action="store_true", help="start image = -1 outside the mask (WMH)")
ap.add_argument("--cases", default="", help="comma-separated subset (random generator still advanced over the others)")
ap.add_argument("--src", default="src"); ap.add_argument("--tgt", default="tgt"); ap.add_argument("--mask", default="mask")
a = ap.parse_args()

diff = build_model().cuda()
ck = torch.load(a.ckpt, map_location="cuda", weights_only=True)
diff.load_state_dict(ck["ema"]); diff.eval()
T = diff.num_timesteps
t0 = min(a.tstart, T - 1)
ix, iy = load_iso(a.iso, "cuda")
print(f"{a.ckpt} step {ck.get('step')} EMA; DDPM T={T}, start t*={t0}, iso start, bg_fix={a.bg_fix}, fp32", flush=True)


def one(cond, x0i):
    x = torch.randn(cond.shape, device=cond.device)
    if t0 < T - 1:
        x = diff.q_sample(x0i, torch.full((1,), t0, device=cond.device, dtype=torch.long), x)
    for i in reversed(range(t0 + 1)):
        x = diff.p_sample(x, torch.full((1,), i, device=cond.device, dtype=torch.long), condition_tensors=cond)
    return x.clamp(-1., 1.)


def skip(shape):
    """Advance the CUDA generator exactly as one() would for a volume of this shape."""
    torch.randn(shape, device="cuda")
    for _ in range(t0 + 1):
        torch.randn(shape, device="cuda")


all_cases = list_cases(a.root, a.split, a.src)
want = set(a.cases.split(",")) if a.cases else set(all_cases)
missing = want - set(all_cases)
assert not missing, f"not in prep/{a.split}/{a.src}: {sorted(missing)}"
has_tgt = os.path.isdir(os.path.join(a.root, "prep", a.split, a.tgt))
keys = ("src", "mask") + (("tgt",) if has_tgt else ())
ds = Volumes(a.root, a.split, keys, all_cases, dirs={"src": a.src, "tgt": a.tgt, "mask": a.mask})
os.makedirs(a.out, exist_ok=True)
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
torch.manual_seed(a.seed)
maes = []
for i, c in enumerate(all_cases):
    shp = np.load(ds.path("src", c), mmap_mode="r").shape
    if c not in want:
        skip((1, 1) + tuple(-(-s // 16) * 16 for s in (shp[2], shp[0], shp[1])))
        continue
    t1 = time.time()
    b = ds[i]
    cond = b["src"][None].cuda()
    x0i = iso_map(cond, ix, iy)
    if a.bg_fix:
        x0i = torch.where(b["mask"].cuda()[None] > 0.5, x0i, torch.full_like(x0i, -1.))
    with torch.no_grad():
        p = one(cond, x0i).float()[0, 0]
    np.save(f"{a.out}/{c}.npy", unpad(from_net(p.cpu().numpy()), shp).astype(np.float16))
    msg = ""
    if has_tgt:
        m = b["mask"].cuda()[0] > 0.5
        maes.append((p - b["tgt"].cuda()[0]).abs()[m].mean().item()); msg = f"  MAE {maes[-1]:.4f} ([-1, 1] scale, in mask)"
    print(f"[{i + 1}/{len(all_cases)}] {c}{msg}  {time.time() - t1:.0f} s", flush=True)
print(f"SAMPLE_DONE {a.split} n={len(want)}" + (f" mean MAE {np.mean(maes):.4f}" if maes else ""), flush=True)
