"""Train the Med-DDPM baseline (source-conditioned 3D DDPM, Med-DDPM U-Net, cosine schedule T = 250, L1 loss on the noise).
Adam lr 1e-5, batch 1, bf16 autocast (TF32 on), seed 42. EMA 0.998, updated every 10 steps; before step 2000 the EMA is a
copy of the model. Each step uses one training case at its own size, padded at the end to a multiple of 16, or a random
--patch crop of it (crop offsets from numpy's global RNG).
Checkpoints <results>/model-<k>.pt every --save_every steps and <results>/model-final.pt at the end, each with keys
step, model, ema, opt, args; a run resumes from the latest model-<k>.pt. Inference uses the "ema" weights.
Usage: python baselines/meddpm/train.py --root <data_root> --results <dir> --steps N [--save_every K --patch X,Y,Z]
(per-data-set settings: README.md)"""
import argparse
import copy
import glob
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
from meddpm_core import Volumes, build_model

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True, help="data root with prep/train/{src,tgt}")
ap.add_argument("--results", required=True)
ap.add_argument("--steps", type=int, required=True)
ap.add_argument("--save_every", type=int, default=5000)
ap.add_argument("--lr", type=float, default=1e-5)
ap.add_argument("--workers", type=int, default=6)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--use_checkpoint", action="store_true", help="gradient checkpointing (same maths, less memory)")
ap.add_argument("--log_every", type=int, default=100)
ap.add_argument("--patch", default="", help="random crop per step, sizes for the tensor axes (z, x, y), multiples of 16; "
                                            "full volume if empty")
ap.add_argument("--src", default="src"); ap.add_argument("--tgt", default="tgt")
a = ap.parse_args()

if __name__ == "__main__":
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    os.makedirs(a.results, exist_ok=True)
    diff = build_model(a.use_checkpoint).cuda()
    ema = copy.deepcopy(diff)
    opt = torch.optim.Adam(diff.parameters(), lr=a.lr)
    step = 0
    cks = sorted(glob.glob(f"{a.results}/model-[0-9]*.pt"), key=lambda p: int(re.findall(r"model-(\d+)", p)[0]))
    if cks:
        ck = torch.load(cks[-1], map_location="cuda", weights_only=True)
        diff.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"])
        step = ck["step"] + 1
        print(f"resumed {cks[-1]} -> step {step}", flush=True)
    print(f"Med-DDPM  params {sum(p.numel() for p in diff.denoise_fn.parameters()) / 1e6:.2f} M", flush=True)
    names = ("src", "tgt")
    dl = torch.utils.data.DataLoader(Volumes(a.root, "train", names, dirs={"src": a.src, "tgt": a.tgt}), batch_size=1,
                                     shuffle=True, num_workers=a.workers, pin_memory=True, persistent_workers=True,
                                     drop_last=True)
    PS = tuple(int(v) for v in a.patch.split(",")) if a.patch else None

    def crop(*vs):
        # vs are (1, 1, z, x, y) tensors, so PS applies to the TENSOR axes (z, x, y), not to the (x, y, z) prep axes.
        # Kept as used for the released pelvis / SynthRAD2025 checkpoints (--patch 256,256,96: z <= 256, x <= 256, y <= 96).
        if PS is None:
            return vs
        sh = vs[0].shape[-3:]; o = [np.random.randint(0, max(1, s - p + 1)) for s, p in zip(sh, PS)]
        sl = (...,) + tuple(slice(oi, oi + p) for oi, p in zip(o, PS))
        return tuple(v[sl] for v in vs)

    t0, run, tl = time.time(), 0.0, time.time()
    torch.cuda.reset_peak_memory_stats()
    while step < a.steps:
        for b in dl:
            if PS is not None:
                b = dict(zip(names, crop(*[b[k] for k in names])))
            x, y = b["src"].cuda(non_blocking=True), b["tgt"].cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                t = torch.randint(0, diff.num_timesteps, (y.shape[0],), device=y.device).long()
                loss = diff.p_losses(y, t, condition_tensors=x)
            opt.zero_grad(set_to_none=True); loss.float().backward(); opt.step()
            run += loss.item()
            if not np.isfinite(loss.item()):
                print("NaN loss at step", step, flush=True); sys.exit(2)
            if step % 10 == 0:
                if step < 2000:
                    ema.load_state_dict(diff.state_dict())
                else:
                    with torch.no_grad():
                        for pe, pm in zip(ema.parameters(), diff.parameters()):
                            pe.mul_(0.998).add_(pm.detach(), alpha=0.002)
            if step % a.log_every == 0 and step:
                sps = (time.time() - tl) / a.log_every; tl = time.time()
                print(f"step {step}  loss {run / a.log_every:.5f}  {sps:.3f} s/step  peak "
                      f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB  {(time.time() - t0) / 3600:.2f} h", flush=True)
                run = 0.0
            if step and step % a.save_every == 0:
                torch.save({"step": step, "model": diff.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                            "args": vars(a)}, f"{a.results}/model-{step // a.save_every}.pt")
            step += 1
            if step >= a.steps:
                break
    torch.save({"step": step - 1, "model": diff.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                "args": vars(a)}, f"{a.results}/model-final.pt")
    print("TRAIN_DONE", flush=True)
