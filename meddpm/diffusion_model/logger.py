"""MODIFIED by the W4 authors, TODO(date: YYYY-MM-DD): replaces Med-DDPM's logger.py (see meddpm/NOTICE).
Stub for the med-ddpm logger module (not part of the packed copy). fp16_util.py imports it at module level, but only
MixedPrecisionTrainer calls it, and W4 never uses that class. Added so `from meddpm.diffusion_model.unet import
create_model` works without the full med-ddpm repository."""


def logkv_mean(key, val):
    pass


def log(*args, **kwargs):
    print(*args, flush=True)
