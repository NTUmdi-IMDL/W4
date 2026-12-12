"""Med-DDPM baseline: model, diffusion process, data access and the isotonic start map.

GaussianDiffusion below is copied from Med-DDPM's diffusion_model/trainer.py (https://github.com/mobaidoctor/med-ddpm,
GPL-3.0), which is itself based on lucidrains' denoising-diffusion-pytorch (MIT License, Copyright (c) 2020 Phil Wang;
see meddpm/LICENSE-denoising-diffusion-pytorch). The U-Net is Med-DDPM's, imported from the repository's meddpm/ folder
(the same code W4 uses).

Modified by the W4 authors, 2026-12-12 (GPL-3.0 section 5(a)):
  - only the parts of GaussianDiffusion used here are kept (conditional model only, i.e. upstream with_condition=True;
    the x_hat terms of upstream, which are always 0, and the unused posterior_mean_coef3 buffer are removed;
    sample(), p_sample_loop(), interpolate(), forward() and the Trainer class are removed). The numerics of the kept
    methods are unchanged, and the buffer names match the released checkpoints;
  - added: build_model(), the data access (Volumes) and the isotonic start map (iso_map).
"""
import json
import os
import sys
from functools import partial

import numpy as np
import torch
from torch import nn

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
from meddpm.diffusion_model.unet import create_model          # Med-DDPM 3D U-Net (meddpm/, shared with W4)
from w4lib.data import pad, unpad, to_net, from_net           # per-case end padding to a multiple of 16; (x,y,z) <-> (1,z,x,y)

__all__ = ["GaussianDiffusion", "build_model", "Volumes", "list_cases", "load_iso", "iso_map", "unpad", "from_net"]

# Network: Med-DDPM U-Net, base 64 channels, channel_mult 1,1,2,3,4, one residual block per encoder level (two per decoder level), input = (x_t, source)
# (2 channels), output = predicted noise. Same settings as W4 except in_channels = 2.
UNET = dict(image_size=192, num_channels=64, num_res_blocks=1, in_channels=2, out_channels=1, channel_mult="1,1,2,3,4",
            learn_sigma=False, class_cond=False, attention_resolutions="16", num_heads=1, num_head_channels=-1,
            num_heads_upsample=-1, use_scale_shift_norm=False, dropout=0, resblock_updown=False, use_fp16=False,
            use_new_attention_order=False)
TIMESTEPS = 250          # cosine schedule, L1 loss on the noise


def extract(a, t, x_shape):
    b, *_ = t.shape
    out = a.gather(-1, t)
    return out.reshape(b, *((1,) * (len(x_shape) - 1)))


def noise_like(shape, device, repeat=False):
    repeat_noise = lambda: torch.randn((1, *shape[1:]), device=device).repeat(shape[0], *((1,) * (len(shape) - 1)))
    noise = lambda: torch.randn(shape, device=device)
    return repeat_noise() if repeat else noise()


def cosine_beta_schedule(timesteps, s=0.008):
    """cosine schedule as proposed in https://openreview.net/forum?id=-NEXDKk8gZ"""
    steps = timesteps + 1
    x = np.linspace(0, steps, steps)
    alphas_cumprod = np.cos(((x / steps) + s) / (1 + s) * np.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return np.clip(betas, a_min=0, a_max=0.999)


class GaussianDiffusion(nn.Module):
    """Conditional 3D DDPM on (B, C, D, H, W) volumes. denoise_fn takes cat([x_t, condition], 1) and t and returns the
    predicted noise."""

    def __init__(self, denoise_fn, *, timesteps=1000, loss_type="l1", betas=None):
        super().__init__()
        self.denoise_fn = denoise_fn
        if betas is not None:
            betas = betas.detach().cpu().numpy() if isinstance(betas, torch.Tensor) else betas
        else:
            betas = cosine_beta_schedule(timesteps)

        alphas = 1. - betas
        alphas_cumprod = np.cumprod(alphas, axis=0)
        alphas_cumprod_prev = np.append(1., alphas_cumprod[:-1])

        timesteps, = betas.shape
        self.num_timesteps = int(timesteps)
        self.loss_type = loss_type

        to_torch = partial(torch.tensor, dtype=torch.float32)
        self.register_buffer("betas", to_torch(betas))
        self.register_buffer("alphas_cumprod", to_torch(alphas_cumprod))
        self.register_buffer("alphas_cumprod_prev", to_torch(alphas_cumprod_prev))

        # calculations for diffusion q(x_t | x_{t-1}) and others
        self.register_buffer("sqrt_alphas_cumprod", to_torch(np.sqrt(alphas_cumprod)))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", to_torch(np.sqrt(1. - alphas_cumprod)))
        self.register_buffer("log_one_minus_alphas_cumprod", to_torch(np.log(1. - alphas_cumprod)))
        self.register_buffer("sqrt_recip_alphas_cumprod", to_torch(np.sqrt(1. / alphas_cumprod)))
        self.register_buffer("sqrt_recipm1_alphas_cumprod", to_torch(np.sqrt(1. / alphas_cumprod - 1)))

        # calculations for posterior q(x_{t-1} | x_t, x_0)
        posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)
        self.register_buffer("posterior_variance", to_torch(posterior_variance))
        # log calculation clipped because the posterior variance is 0 at the beginning of the diffusion chain
        self.register_buffer("posterior_log_variance_clipped", to_torch(np.log(np.maximum(posterior_variance, 1e-20))))
        self.register_buffer("posterior_mean_coef1", to_torch(betas * np.sqrt(alphas_cumprod_prev) / (1. - alphas_cumprod)))
        self.register_buffer("posterior_mean_coef2",
                             to_torch((1. - alphas_cumprod_prev) * np.sqrt(alphas) / (1. - alphas_cumprod)))

    def predict_start_from_noise(self, x_t, t, noise):
        return (extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t -
                extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * noise)

    def q_posterior(self, x_start, x_t, t):
        posterior_mean = (extract(self.posterior_mean_coef1, t, x_t.shape) * x_start +
                          extract(self.posterior_mean_coef2, t, x_t.shape) * x_t)
        posterior_variance = extract(self.posterior_variance, t, x_t.shape)
        posterior_log_variance_clipped = extract(self.posterior_log_variance_clipped, t, x_t.shape)
        return posterior_mean, posterior_variance, posterior_log_variance_clipped

    def p_mean_variance(self, x, t, clip_denoised, c):
        x_recon = self.predict_start_from_noise(x, t=t, noise=self.denoise_fn(torch.cat([x, c], dim=1), t))
        if clip_denoised:
            x_recon.clamp_(-1., 1.)
        return self.q_posterior(x_start=x_recon, x_t=x, t=t)

    @torch.no_grad()
    def p_sample(self, x, t, condition_tensors=None, clip_denoised=True, repeat_noise=False):
        b, *_, device = *x.shape, x.device
        model_mean, _, model_log_variance = self.p_mean_variance(x=x, t=t, c=condition_tensors,
                                                                 clip_denoised=clip_denoised)
        noise = noise_like(x.shape, device, repeat_noise)     # drawn at every step, also at t == 0
        nonzero_mask = (1 - (t == 0).float()).reshape(b, *((1,) * (len(x.shape) - 1)))   # no noise when t == 0
        return model_mean + nonzero_mask * (0.5 * model_log_variance).exp() * noise

    def q_sample(self, x_start, t, noise=None):
        noise = noise if noise is not None else torch.randn_like(x_start)
        return (extract(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start +
                extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise)

    def p_losses(self, x_start, t, condition_tensors=None, noise=None):
        noise = noise if noise is not None else torch.randn_like(x_start)
        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)
        x_recon = self.denoise_fn(torch.cat([x_noisy, condition_tensors], dim=1), t)
        if self.loss_type == "l1":
            return (noise - x_recon).abs().mean()
        if self.loss_type == "l2":
            return torch.nn.functional.mse_loss(x_recon, noise)
        raise NotImplementedError(self.loss_type)


def build_model(use_checkpoint=False):
    net = create_model(use_checkpoint=use_checkpoint, **UNET)
    return GaussianDiffusion(net, timesteps=TIMESTEPS, loss_type="l1")


# ---------------------------------------------------------------- data
# <root>/prep/<split>/{src,tgt,mask}/<case>.npy (written by prep/*.py): variable-size crops in nibabel (x, y, z) order,
# src / tgt float16 in [-1, 1] (background -1), mask uint8. Each volume is padded at the END of every axis to a multiple
# of 16 (fill -1, masks 0) and returned as a (1, z, x, y) float32 tensor.

def list_cases(root, split, src="src"):
    """Cases of a split, sorted by name. The sampling noise depends on this order (one seed per run)."""
    return sorted(f[:-4] for f in os.listdir(os.path.join(root, "prep", split, src)) if f.endswith(".npy"))


class Volumes(torch.utils.data.Dataset):
    """Returns {"case": name, <key>: (1, z, x, y) float32 tensor} for the requested keys. `dirs` maps a key to its folder
    name under prep/<split>/ (default: the key itself)."""

    def __init__(self, root, split, keys, cases=None, dirs=None):
        self.root, self.split, self.keys = root, split, keys
        self.dirs = dirs or {}
        self.cases = cases if cases is not None else list_cases(root, split, self.dirs.get("src", "src"))

    def __len__(self):
        return len(self.cases)

    def path(self, key, case):
        return os.path.join(self.root, "prep", self.split, self.dirs.get(key, key), f"{case}.npy")

    def __getitem__(self, i):
        c = self.cases[i]
        out = {"case": c}
        for k in self.keys:
            a = np.load(self.path(k, c))
            fill = -1.0 if a.dtype != np.uint8 and a.dtype != bool else 0
            out[k] = to_net(pad(a.astype(np.float32), fill))
        return out


# ---------------------------------------------------------------- isotonic start map (fit_iso.py)

def load_iso(path, device):
    iso = json.load(open(path))
    return (torch.tensor(iso["x"], device=device, dtype=torch.float32),
            torch.tensor(iso["y"], device=device, dtype=torch.float32))


def iso_map(v, ix, iy):
    """Piecewise-linear interpolation of the fitted isotonic map, constant outside its range, clipped to [-1, 1]."""
    vv = v.float().clamp(ix[0], ix[-1]).contiguous()
    k = torch.searchsorted(ix, vv).clamp(1, len(ix) - 1)
    x0_, x1_, y0_, y1_ = ix[k - 1], ix[k], iy[k - 1], iy[k]
    return (y0_ + (y1_ - y0_) * (vv - x0_) / (x1_ - x0_ + 1e-12)).clamp(-1., 1.).to(v.dtype)
