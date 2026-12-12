"""VolDiT inference with the released checkpoints (single-step, after endpoint fine-tuning).

Per case (cases of the split in sorted order):
  1. source crop <root>/prep/<split>/src/<case>.npy -> centred canvas (background -1) -> KL encoder posterior mean
     (fp32), as encode_images.py did for training;
  2. one DiT step from t = T - 1: x ~ N(0, I) (torch.manual_seed(seed) once, one draw per case in split order),
     v_hat = DiT(x, t, cond = z_src * scale_factor) with the EMA weights,
     z = (sqrt(abar_T) * x - sqrt(1 - abar_T) * v_hat) / scale_factor;
  3. decode with the same autoencoder, clip to [-1, 1], cut the canvas back to the crop grid and write
     <out>/<case>.npy (float16), the input of evaluation/*.py.
Steps 2-3 run under fp16 autocast unless --fp32 (the paper's test predictions: fp16 autocast, seed 42).
--case selects cases but still draws the noise of every case of the split in order, so a selected case gets the
same noise as in a full run.

Usage: python predict.py --dataset sr23brain --root DATA_ROOT --ae sr23brain_VolDiT_ae.pth \
           --dit sr23brain_VolDiT_dit.pth --split test [--out DIR] [--voldit PATCHED_VOLDIT_CLONE]
Default output: <root>/unified/aux/<split>/voldit/ (next to the W4 predictions)."""
import argparse, json, os
import numpy as np, torch
from omegaconf import OmegaConf
from common import DATASETS, add_voldit_to_path, cases, config_paths, cut_canvas, pad_canvas

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", choices=sorted(DATASETS), required=True)
ap.add_argument("--root", required=True)
ap.add_argument("--ae", required=True, help="<ds>_VolDiT_ae.pth (autoencoder state dict)")
ap.add_argument("--dit", required=True, help="<ds>_VolDiT_dit.pth (endpoint fine-tuned DiT, EMA weights are used)")
ap.add_argument("--split", default="test")
ap.add_argument("--out", default="", help="output folder (default <root>/unified/aux/<split>/<name>)")
ap.add_argument("--name", default="voldit")
ap.add_argument("--case", default="", help="comma-separated subset of the split")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--fp32", action="store_true", help="no fp16 autocast for the DiT step and the decoder")
ap.add_argument("--ae_cfg", default=""); ap.add_argument("--dit_cfg", default="")
ap.add_argument("--voldit", default="")
a = ap.parse_args()
add_voldit_to_path(a.voldit)
from src.models.dit import DiT3D
from src.models.ddimscheduler import DDIMScheduler
from src.config_utils import build_stage1, get_dit_params, get_dit_scheduler

CANVAS = DATASETS[a.dataset]["canvas"]
ae_cfg, dit_cfg = config_paths(a.dataset)
scfg, dcfg = OmegaConf.load(a.ae_cfg or ae_cfg), OmegaConf.load(a.dit_cfg or dit_cfg)
SF = float(dcfg.training.scale_factor)
dev = torch.device("cuda")

stage1 = build_stage1(scfg).to(dev).eval()
sk = torch.load(a.ae, map_location="cpu", weights_only=False)
stage1.load_state_dict(sk["model"] if isinstance(sk, dict) and "model" in sk else sk)
dit = DiT3D(**get_dit_params(dcfg)).to(dev).eval()
c = torch.load(a.dit, map_location="cpu", weights_only=False)
dit.load_state_dict(c["model"]); dit.load_state_dict(c["ema"]["shadow"], strict=False)
sch = DDIMScheduler(**get_dit_scheduler(dcfg)); T = sch.num_train_timesteps - 1
ac = sch.alphas_cumprod[T].to(dev).float()
lat_shape = (1, int(dcfg.dit.params.in_channels)) + tuple(s // 8 for s in CANVAS)
print(f"VolDiT {a.dataset}: DiT {c.get('epoch')}, one step from t={T} (abar={float(ac):.6f}), SF={SF}, "
      f"canvas {CANVAS}, fp32={a.fp32}, seed={a.seed}", flush=True)

od = a.out or f"{a.root}/unified/aux/{a.split}/{a.name}"; os.makedirs(od, exist_ok=True)
all_cases = cases(a.root, a.split)
sel = set(a.case.split(",")) if a.case else set(all_cases)
assert sel <= set(all_cases), sorted(sel - set(all_cases))
torch.manual_seed(a.seed)
for cs in all_cases:
    if cs not in sel:
        torch.randn(lat_shape, device=dev)          # keep the noise sequence of a full run
        continue
    src = np.load(f"{a.root}/prep/{a.split}/src/{cs}.npy").astype(np.float32)
    meta = json.load(open(f"{a.root}/prep/{a.split}/meta/{cs}.json"))
    shp = tuple(h - l for l, h in zip(meta["crop_lo"], meta["crop_hi"])) if "crop_lo" in meta else src.shape
    assert src.shape == shp, (cs, src.shape, shp)
    x_src = torch.from_numpy(pad_canvas(src, CANVAS))[None, None].to(dev)
    with torch.no_grad():
        z_src = stage1.encode_stage_2_inputs(x_src).float()               # (1, 16, *CANVAS / 8), fp32
    assert tuple(z_src.shape) == lat_shape, z_src.shape
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=not a.fp32):
        cond = z_src * SF; x = torch.randn_like(cond)
        v = dit(x, t=torch.tensor([T], device=dev).long(), cond=cond).float()
        z = (ac.sqrt() * x - (1 - ac).sqrt() * v) / SF
        vol = stage1.decode_stage_2_outputs(z.float())[0, 0].float().cpu().numpy()
    vol = np.clip(vol, -1, 1)
    assert vol.shape == tuple(CANVAS), vol.shape
    np.save(f"{od}/{cs}.npy", cut_canvas(vol, shp).astype(np.float16))
    print(f"  {cs}", flush=True)
print(f"VOLDIT_PREDICT_DONE {a.dataset} {a.split} n={len(sel)} -> {od}", flush=True)
