"""JiR inference on the W4 preprocessing (SynthRAD2023 brain / pelvis, SynthRAD2025, WMH).

Input:  <root>/prep/<split>/src/<case>.npy (prep/synthrad.py or prep/wmh.py), converted on the fly exactly like
        jir_cache.py: (x, y, z) -> (z, y, x), centre-pad each axis to a multiple of 32 with -1, (v + 1) / 2.
Model:  the patched JiR repository (jir.patch) and a best-validation-MSE checkpoint (e.g. sr23brain_JiR.ckpt).
Sample: DiffusionModel.validation_step without the metrics: BiF flow starting from x0 = input,
        num_sampling_steps from the config (1 = a single deterministic Euler step), clamp to [0, 1].
Output: <out_dir>/<case>.npy, float16, crop grid and axis order of prep/<split>/tgt, values in [-1, 1]
        (padding cropped off, v * 2 - 1, back to (x, y, z)). This is the prediction format read by evaluation/.

Usage (from anywhere; --jir points to the patched JiR clone):
  python predict_jir.py --jir /path/to/JiR --cfg configs/native/sr23brain.yaml --ckpt sr23brain_JiR.ckpt \
      --root /path/to/data_ct --split test --out_dir /path/to/pred/jir
Optional check: --check_valstep compares the first case with model.validation_step() (max |diff| <= 1e-5).
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jir_cache import to_padded01  # noqa: E402  (same input conversion as the training cache)

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--jir", required=True, help="patched JiR repository (upstream + jir.patch)")
ap.add_argument("--cfg", required=True, help="task config, e.g. configs/native/sr23brain.yaml")
ap.add_argument("--ckpt", required=True, help="JiR checkpoint (<ds>_JiR.ckpt or best_mse_epoch<N>.ckpt)")
ap.add_argument("--root", required=True, help="data root that holds prep/<split>/src")
ap.add_argument("--split", default="test")
ap.add_argument("--out_dir", required=True)
ap.add_argument("--cases", nargs="*", default=None, help="only these cases (default: all in the split)")
ap.add_argument("--check_valstep", action="store_true")
a = ap.parse_args()

sys.path.insert(0, os.path.abspath(a.jir))
import configs  # noqa: E402  (JiR)
from omegaconf import OmegaConf  # noqa: E402
from data.utils import rescale, revert_rescale  # noqa: E402
from models.diffusion_model import DiffusionModel  # noqa: E402

# Same as configs.load_and_merge_config(), but the task config may live outside JiR/configs.
cfg = OmegaConf.merge(OmegaConf.create(configs.default_config), OmegaConf.load(a.cfg))
assert cfg.model_cfg.model_type == "diffusion" and not cfg.data_cfg.get("patch_based", False)
m = DiffusionModel(cfg)
sd = torch.load(a.ckpt, map_location="cpu", weights_only=False)["model"]
miss, unexp = m.load_state_dict(sd, strict=False)
assert not unexp, unexp[:5]
# The best-metric checkpoints store the online weights only (use_ema is False in all configs).
assert all(k.startswith("net_ema") for k in miss), [k for k in miss if not k.startswith("net_ema")][:5]
m = m.cuda().eval()
print(f"loaded {a.ckpt}: {len(sd)} tensors; sampler {m.method} x{m.steps}, flow {m.flow_mode}", flush=True)


@torch.no_grad()
def sample(x01):
    """DiffusionModel.validation_step minus the metrics (same code path, same order)."""
    x0 = rescale(x01)
    y = torch.zeros(1, dtype=torch.long, device=x0.device)
    z = m.noise_scale * torch.randn_like(x0) if m.flow_mode.lower() == "nif" else x0.clone()
    ts = torch.linspace(0.0, 1.0, m.steps + 1, device=x0.device)
    ts = ts.view(-1, 1, *([1] * (z.ndim - 1))).expand(-1, 1, *([1] * (z.ndim - 1)))
    step = {"euler": m._euler_step, "heun": m._heun_step}[m.method]
    c = x0 if m.use_img_cond else None
    for i in range(m.steps - 1):
        z = step(z, ts[i], ts[i + 1], y, img_cond=c)
    s = m._euler_step(z, ts[-2], ts[-1], y, img_cond=c)
    return torch.clamp(revert_rescale(s), 0.0, 1.0)


src = f"{a.root}/prep/{a.split}/src"
cases = a.cases or sorted(f[:-4] for f in os.listdir(src) if f.endswith(".npy"))
os.makedirs(a.out_dir, exist_ok=True)
for k, c in enumerate(cases, 1):
    mr = np.load(f"{src}/{c}.npy")
    x, (shp, lo) = to_padded01(mr)
    xt = torch.from_numpy(x)[None, None].cuda()
    p = sample(xt)
    if a.check_valstep and k == 1:
        b = {"input": xt, "target": xt, "cls_code": torch.zeros(1, dtype=torch.long, device="cuda")}
        with torch.no_grad():
            b, _ = m.validation_step(b)
        d = float((b["prediction"] - p).abs().max())
        print(f"CHECK validation_step max|diff| = {d:.2e}", flush=True)
        assert d <= 1e-5, d
    p = p[0, 0, lo[0]:lo[0] + shp[0], lo[1]:lo[1] + shp[1], lo[2]:lo[2] + shp[2]].float().cpu().numpy()
    v = (p * 2 - 1).transpose(2, 1, 0).astype(np.float16)
    assert v.shape == mr.shape, (c, v.shape, mr.shape)
    np.save(f"{a.out_dir}/{c}.tmp.npy", v)
    os.replace(f"{a.out_dir}/{c}.tmp.npy", f"{a.out_dir}/{c}.npy")
    print(f"[{k}/{len(cases)}] {c} {mr.shape}", flush=True)
print("PREDICT_DONE", a.out_dir, flush=True)
