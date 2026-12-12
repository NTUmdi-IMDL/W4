"""Endpoint fine-tuning of a trained VolDiT DiT (the last step of our adaptation).

Only the final time step t = T - 1 is trained: the input is pure noise eps (plus the scaled source latent as the
concatenated condition), the prediction is turned into x0_hat = sqrt(abar_T) * eps - sqrt(1 - abar_T) * v_hat and
regressed to the scaled target latent with an MSE loss. This is exactly the single step used at inference
(predict.py), so the released DiT is sampled in one step.

Everything else continues the DiT training state of the starting checkpoint: weights, AdamW state and learning rate
(decayed by optim.lr_gamma once per epoch-equivalent of updates, as in the upstream schedule), EMA (training.ema_decay),
batch size, AMP fp16 with GradScaler and gradient clipping at 1.0. Latents are read from disk per batch (the upstream
precomputed-latent loader has no augmentation either).

Usage: python finetune_endpoint.py --cfg configs/sr23brain_dit.yaml --ckpt WORK/dit/checkpoint_epoch_2049.pth \
           --train_csv WORK/dit_train.csv --out_dir WORK/ft_B --updates 30000 --save_at 10000,20000,30000 --seed 42 \
           [--voldit PATCHED_VOLDIT_CLONE]
The checkpoint written at the last update (ft_<updates>.pth) is the released <ds>_VolDiT_dit.pth."""
import argparse, csv, time
from pathlib import Path
import torch, torch.nn.functional as F
from torch import amp
from omegaconf import OmegaConf
from common import add_voldit_to_path

ap = argparse.ArgumentParser()
ap.add_argument("--cfg", required=True)
ap.add_argument("--ckpt", required=True, help="DiT checkpoint of train_dit.py (checkpoint_epoch_<E>.pth)")
ap.add_argument("--train_csv", required=True, help="dit_train.csv: columns image (target latent), t1w (source latent)")
ap.add_argument("--out_dir", required=True)
ap.add_argument("--updates", type=int, default=30000)
ap.add_argument("--save_at", default="5000,10000,20000,30000")
ap.add_argument("--n", type=int, default=100000, help="use only the first n training cases (smoke tests)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--voldit", default="")
a = ap.parse_args()
add_voldit_to_path(a.voldit)
from src.models.dit import DiT3D
from src.models.ddpmscheduler import DDPMScheduler
from src.models.ema import EMA
from src.config_utils import get_dit_params, get_dit_scheduler

dev = torch.device("cuda")
cfg = OmegaConf.load(a.cfg)
SF = float(cfg.training.scale_factor)
BS = int(cfg.training.batch_size)
save_at = {int(s) for s in a.save_at.split(",")}
out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)

rows = list(csv.DictReader(open(a.train_csv)))[: a.n]
ld = lambda k, idx: torch.stack([torch.load(rows[i][k], weights_only=False).float() for i in idx.tolist()])
N = len(rows); steps_per_epoch = (N + BS - 1) // BS   # as the upstream DataLoader (drop_last=False)

model = DiT3D(**get_dit_params(cfg)).to(dev)
ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
model.load_state_dict(ck["model"])
opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.optim.lr))
opt.load_state_dict(ck["optimizer"])
lr0 = opt.param_groups[0]["lr"]
ema = EMA(model, decay=float(cfg.training.ema_decay))
ema.load_state_dict(ck["ema"])
scaler = amp.GradScaler("cuda")
sch = DDPMScheduler(**get_dit_scheduler(cfg))
T = sch.num_train_timesteps - 1
acT = sch.alphas_cumprod[T].to(dev).float()
print(f"endpoint fine-tuning from epoch {ck['epoch']}  lr {lr0:.3e}  abar_T={float(acT):.6f}  SF={SF}", flush=True)

g_data = torch.Generator().manual_seed(a.seed)                 # data order
g_noise = torch.Generator(device=dev).manual_seed(a.seed + 1)  # training noise
model.train()
upd, perm, pi = 0, None, 0
run_loss, run_n, tlast = 0.0, 0, time.time()
while upd < a.updates:
    if perm is None or pi >= N:
        perm, pi = torch.randperm(N, generator=g_data), 0
    idx = perm[pi: pi + BS]; pi += BS
    z0 = ld("image", idx).to(dev) * SF     # target latent
    cond = ld("t1w", idx).to(dev) * SF     # source latent
    noise = torch.randn(z0.shape, device=dev, generator=g_noise)
    opt.zero_grad(set_to_none=True)
    with amp.autocast(device_type="cuda"):
        ts = torch.full((z0.shape[0],), T, device=dev, dtype=torch.long)
        pred = model(noise, t=ts, y=None, cond=cond)          # input: noise and condition only
        x0 = acT.sqrt() * noise - (1 - acT).sqrt() * pred.float()
        loss = F.mse_loss(x0, z0.float())
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt); scaler.update()
    ema.update()
    upd += 1
    if upd % steps_per_epoch == 0:                               # upstream schedule: lr x lr_gamma per epoch
        for pg in opt.param_groups:
            pg["lr"] *= float(cfg.optim.lr_gamma)
    run_loss += loss.item(); run_n += 1
    if upd % 500 == 0:
        print(f"{upd}: loss {run_loss / run_n:.5f}  lr {opt.param_groups[0]['lr']:.3e}  "
              f"{500 / (time.time() - tlast):.1f} it/s", flush=True)
        run_loss, run_n, tlast = 0.0, 0, time.time()
    if upd in save_at:
        state = {"epoch": f"{ck['epoch']}+B{upd}", "updates": upd, "mode": "B",
                 "model": model.state_dict(), "ema": ema.state_dict()}
        if upd == a.updates:
            state["optimizer"] = opt.state_dict()
        tmp = out / f".ft_{upd}.tmp"
        torch.save(state, tmp); tmp.rename(out / f"ft_{upd}.pth")
        print(f"saved ft_{upd}.pth", flush=True)
print("FT_DONE", flush=True)
