"""W4: enhancement-weighted regression for 3D medical image translation (source volume -> target volume).

This file contains the whole method. It is organised in six sections, meant to be read from top to bottom:

  1. Method            (this docstring)   what W4 does and how it differs from plain L2 regression
  2. Enhancement mask  enh_region, enh_mask, make_masks, check_masks
  3. Model             build_model, forward, ema_update, load_ema
  4. Loss              weighted_l2
  5. Training          train          (used for both stages, L2 and W4)
  6. Inference         predict

Supporting code lives in w4lib/ (settings, data loading, checkpoint files, run logs) and is not needed to understand
the method. The network itself comes from Med-DDPM (meddpm/).

1. Method
---------
Task. Given a source volume (e.g. MR, T1w) predict the target volume of another contrast or modality (e.g. CT, T1CE,
FLAIR) for the same patient. Source and target are co-registered, intensity-normalised to [-1, 1] (background -1)
and stored per case; see w4lib/data.py for the file layout.

Model. A 3D U-Net maps the whole source volume to the target volume in a single forward pass. The network is the
Med-DDPM U-Net, but it is used as a plain regression network: the diffusion timestep input is always 0 and there is
no noise and no iterative sampling.

Training has two stages that differ only in the loss:

  L2 stage:  loss = mean((pred - tgt)^2)                                  (plain MSE, trained from scratch)
  W4 stage:  loss = mean(w * (pred - tgt)^2) / mean(w),  w = 1 + lambda * M,  lambda = 4
             (continues from the last L2 state)

Why the weighting. With plain MSE, the few voxels where the target carries information that the source does not
show (for example contrast enhancement, lesions, or bone that is dark on MR) contribute very little to the average
loss, so the network learns to predict them poorly. W4 gives those voxels 1 + lambda = 5 times the weight of the
others. Dividing by mean(w) keeps the loss on the same scale as the plain MSE, so the learning rate does not need to
change between the stages.

Enhancement mask M (called `enh` in file and config names). M marks the voxels that the source cannot explain with a
simple linear intensity mapping. Inside a region (the dataset mask, optionally dilated):
  1. fit tgt ~ k * src + b by least squares,
  2. take the residual r = tgt - (k * src + b),
  3. M = region & (r >= 98th percentile of r inside the region) & (r > 0),
i.e. the 2 % of voxels that are much brighter in the target than the linear fit predicts. M depends only on the
data, so it is computed once per training case before training, and never on validation or test cases. At inference
M is not used: the network sees the source volume only.

Usage (all settings come from configs/<task>.yaml; any of them can be overridden as --key value):
  python w4.py mask    --task ct                       # section 2: compute M for the training cases
  python w4.py train   --task ct --stage l2            # section 5: L2 stage
  python w4.py train   --task ct --stage w4            # section 5: W4 stage (starts from the L2 state)
  python w4.py predict --task ct --ckpt runs/w4/latest.pt --name w4      # section 6: predictions for val and test
run.sh runs these four steps in this order.
"""
import copy, hashlib, json, math, os, random, sys, time
from functools import partial
from multiprocessing import Pool

import numpy as np, torch
import torch.nn.functional as F
from scipy import ndimage
from meddpm.diffusion_model.unet import create_model             # Med-DDPM 3D U-Net (meddpm/)
from w4lib import config, checkpoint                             # settings (configs/<task>.yaml), checkpoints
from w4lib.data import Store, Volumes, unpad, from_net           # data layout and loading
from w4lib.runlog import InferLog                                # run logging (reproducibility only)


# =====================================================================================================================
# 2. Enhancement mask M
#
#    This section turns a (source, target, mask) triple into the binary mask M used by the W4 loss.
#    - enh_region:   chooses the region in which the linear fit is done.
#    - enh_mask:     the rule itself (linear fit -> residual -> top 2 % positive residuals), for one case.
#    - make_masks:   applies the rule to every training case and saves the result (command: w4.py mask).
#    - check_masks:  called by the W4 training stage to make sure the saved masks match the current settings.
#    The saved masks are reused by training, so this section also records the settings that produced them
#    (params.json) and refuses to mix masks made with different settings.
# =====================================================================================================================

def enh_region(mask, how):
    """Region in which the linear fit of enh_mask is computed (config key `enh_region`).

    Args:
        mask: bool array (x, y, z), the dataset mask of the case (body / head / brain mask).
        how:  "mask"          use the mask as it is (SynthRAD body mask, WMH head mask);
              "mask_dilate5"  5 binary dilations of the mask (6-connected structuring element), so the fit also
                              sees the tissue just around it
                              (used for the T1CE data, where the mask is a tight brain mask).
    Returns:
        bool array of the same shape.
    """
    if how == "mask":
        return mask
    if how == "mask_dilate5":
        return ndimage.binary_dilation(mask, iterations=5)
    raise ValueError(f"enh_region {how!r}: use mask or mask_dilate5")


def enh_mask(src, tgt, region, pct=98.0):
    """The enhancement mask M of one case.

    Inside `region`, the target intensity is modelled as a linear function of the source intensity,
    tgt ~ k * src + b (ordinary least squares, slope k = cov(src, tgt) / var(src)). Voxels whose target is much
    brighter than this prediction are the ones the source cannot explain; M keeps the top (100 - pct) % of those
    residuals, and only positive ones (brighter than predicted, not darker).

    Args:
        src, tgt: float arrays (x, y, z), the normalised source and target volumes.
        region:   bool array (x, y, z), from enh_region.
        pct:      percentile threshold (config key `enh_pct`, 98 = top 2 %).
    Returns:
        bool array (x, y, z); True = voxel in M. Always False outside the region.
    """
    x, t = src[region].astype(np.float64), tgt[region].astype(np.float64)       # voxels inside the region, float64
    k = np.cov(x, t, bias=True)[0, 1] / max(x.var(), 1e-8); b = t.mean() - k * x.mean()     # least-squares fit
    r = tgt - (k * src + b)                                                                  # residual
    return region & (r >= np.percentile(r[region], pct)) & (r > 0)                          # top 2 %, positive only


MASK_SETTINGS = ("root", "split_csv", "src", "tgt", "mask", "enh_region", "enh_pct")   # recorded in params.json


def mask_settings(a):
    """The settings that determine M (data location, folder names, region rule, percentile), as a dict.

    Stored in params.json next to the masks and compared before the masks are reused. The data root is normalised
    so that the same folder written in two ways (e.g. with or without a trailing slash) counts as the same setting.
    """
    d = {k: getattr(a, k) for k in MASK_SETTINGS}
    d["root"] = os.path.normpath(os.path.abspath(d["root"]))     # same folder written differently = same setting
    return d


def check_masks(a, S, cases):
    """Make sure the W4 stage trains with masks that match the current settings. Stops (SystemExit) otherwise.

    Called at the start of the W4 stage, before anything is trained. Three things are checked:
      1. masks exist at all (params.json is written by make_masks),
      2. they were made with the current settings (e.g. enh_pct or enh_region were not changed afterwards),
      3. every training case has a mask file.
    Without this check a run could record one setting in its checkpoint while training with masks of another.

    Args:
        a:     the resolved settings (w4lib.config.parse).
        S:     the data store (w4lib.data.Store).
        cases: the training cases that will be used.
    """
    out = S.aux_dir("train", "enh")
    pj = os.path.join(out, "params.json")
    if not os.path.exists(pj):
        raise SystemExit(f"no masks in {out}: run  python w4.py mask --task {a.task_name}  first (same options).")
    old, now = json.load(open(pj)), mask_settings(a)
    if old != now:
        diff = {k: (old.get(k), now[k]) for k in now if old.get(k) != now[k]}      # only the settings that differ
        raise SystemExit(f"masks in {out} were made with other settings (made with, now): {diff}. "
                         "Run w4.py mask with a new --work, or delete that folder and run it again.")
    missing = [c for c in cases if not os.path.exists(os.path.join(out, c + ".npy"))]
    if missing:
        raise SystemExit(f"masks missing for {len(missing)} training cases (e.g. {missing[:3]}) in {out}: run w4.py mask.")


def _mask_one(S, a, out, c):
    """Compute and save M for one training case (run in a worker process by make_masks).

    A mask file that already exists is not overwritten; instead it is compared with the freshly computed mask.
    This way the QC numbers returned here always describe the mask that training will actually read.

    Returns:
        (case, number of voxels in M, number of voxels in the region, ok)
        ok = False if an existing file differs from the recomputed mask.
    """
    p = os.path.join(out, c + ".npy")
    src, tgt, mask = (S.raw("train", k, c) for k in ("src", "tgt", "mask"))     # unpadded (x, y, z) arrays
    region = enh_region(mask, a.enh_region)
    m = enh_mask(src, tgt, region, a.enh_pct)
    if os.path.exists(p):
        ok = np.array_equal(np.load(p).astype(bool), m)
    else:                                                    # write to .tmp, then rename: never a half-written file
        np.save(p + ".tmp.npy", m.astype(np.uint8)); os.replace(p + ".tmp.npy", p); ok = True
    return c, int(m.sum()), int(region.sum()), ok


def make_masks(a):
    """Command `w4.py mask`: compute M for every training case.

    Outputs, all under <root>/<work>/aux/train/:
      enh/<case>.npy   the mask of each case (uint8, same (x, y, z) grid as the prepared images)
      enh/params.json  the settings that produced the masks (see mask_settings)
      enh_qc.csv       per case: voxels in M and voxels in the region (M is about 2 % of the region by design)

    Cases are processed in parallel (a.procs worker processes). The run stops, without changing anything already
    saved, if existing masks were made with other settings or differ from the current rule.
    """
    S = Store(a, {"train": ("src", "tgt", "mask")})          # checks that these folders exist before starting
    out = S.aux_dir("train", "enh")
    os.makedirs(out, exist_ok=True)
    settings = mask_settings(a)
    pj = os.path.join(out, "params.json")
    if os.path.exists(pj):                                   # masks from an earlier run: settings must be the same
        old = json.load(open(pj))
        if old != settings:
            raise SystemExit(f"{out} was made with {old}, not {settings}. Use another --work, or delete that folder.")
    with Pool(a.procs) as pool:
        res = pool.map(partial(_mask_one, S, a, out), S.cases("train"))
    bad = [c for c, _, _, ok in res if not ok]
    if bad:
        raise SystemExit(f"existing masks differ from the current rule for {len(bad)} cases (e.g. {bad[:3]}) in {out}. "
                         "Delete that folder to recompute them.")
    json.dump(settings, open(pj, "w"), indent=1)             # written last: only after every mask is in place
    with open(os.path.join(a.work, "aux", "train", "enh_qc.csv"), "w") as f:
        f.write("case,enh_vox,region_vox\n" + "".join(f"{c},{n},{r}\n" for c, n, r, _ in res))
    frac = np.array([n / max(r, 1) for _, n, r, _ in res])  # fraction of the region in M, per case
    print(f"ENH_DONE {a.task_name} {len(res)} cases; enh fraction of region median {np.median(frac):.4f} "
          f"min {frac.min():.4f} max {frac.max():.4f}", flush=True)


# =====================================================================================================================
# 3. Model
#
#    The network is the 3D U-Net of Med-DDPM, used for direct regression:
#    - input: 1 channel (the source volume); output: 1 channel (the predicted target volume);
#    - 5 resolution levels with 64, 64, 128, 192, 256 channels (num_channels 64 x channel_mult 1,1,2,3,4),
#      one residual block per encoder level and two per decoder level, 4 down-/up-sampling steps, so volume
#      sizes must be multiples of 16
#      (w4lib/data.py pads every case accordingly);
#    - self-attention only in the bottleneck. (attention_resolutions="16" is converted by Med-DDPM to the
#      downsampling factor 192 // 16 = 12, which no level reaches, so no extra attention layers are added);
#    - the diffusion timestep input is always 0: the network never sees noise, it is a plain regression network.
#    The same settings are used for every task and for both training stages.
# =====================================================================================================================

UNET = dict(image_size=192, num_channels=64, num_res_blocks=1, channel_mult="1,1,2,3,4", learn_sigma=False,
            class_cond=False, attention_resolutions="16", num_heads=1, num_head_channels=-1, num_heads_upsample=-1,
            use_scale_shift_norm=False, dropout=0, resblock_updown=False, use_fp16=False, use_new_attention_order=False,
            out_channels=1)


def build_model(grad_ckpt=False):
    """Create the 3D U-Net (1 input channel, 1 output channel) with the settings in UNET.

    Args:
        grad_ckpt: gradient checkpointing. Recomputes activations in the backward pass to save GPU memory;
                   the result is the same, training is only slower.
    """
    return create_model(use_checkpoint=grad_ckpt, in_channels=1, **UNET)


def forward(net, x):
    """Predict the target volume: pred = net(x), with the diffusion timestep fixed at 0.

    Args:
        net: the U-Net (training weights or EMA weights).
        x:   source volume tensor, shape (batch, 1, z, x, y), on the GPU.
    Returns:
        predicted target, same shape, float32. Runs in bfloat16 autocast for speed and memory; the output is cast
        back to float32 before the loss is computed.
    """
    t0 = torch.zeros(x.shape[0], device=x.device, dtype=torch.long)    # timestep 0 for every volume in the batch
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return net(x, t0).float()


def ema_update(ema, model, decay):
    """Exponential moving average of the weights: ema = decay * ema + (1 - decay) * model (decay = 0.999).

    The EMA weights change more smoothly than the training weights; they are the ones used for validation,
    for choosing best.pt and for inference.
    """
    with torch.no_grad():
        for pe, pm in zip(ema.parameters(), model.parameters()):
            pe.lerp_(pm, 1 - decay)                          # pe += (1 - decay) * (pm - pe)


def load_ema(path):
    """Load a checkpoint and return (network with its EMA weights in eval mode on the GPU, full checkpoint dict)."""
    # CPU first, then copy only the weights to GPU. weights_only=True: a checkpoint holds tensors and plain Python
    # values only, so nothing else is unpickled when a downloaded file is loaded.
    ck = torch.load(path, map_location="cpu", weights_only=True)
    net = build_model().cuda().eval()
    net.load_state_dict(ck["ema"])
    return net, ck


# =====================================================================================================================
# 4. Loss
#
#    The only difference between the two training stages. L2 uses the plain mean squared error; W4 multiplies the
#    squared error of every voxel in M by 1 + lambda (= 5 with lambda = 4) and normalises by the mean weight, so the
#    loss stays on the scale of the plain MSE.
# =====================================================================================================================

def weighted_l2(pred, tgt, m, lam):
    """W4 loss: loss = mean(w * (pred - tgt)^2) / mean(w), with w = 1 + lam * M.

    Args:
        pred, tgt: predicted and true target volumes, same shape.
        m:         the enhancement mask M as 0 / 1 values, same shape.
        lam:       weight of the voxels in M (config key `enh_lambda`, 4). lam = 0 gives the plain MSE.
    Returns:
        scalar loss tensor.
    """
    w = 1.0 + lam * m                                        # 1 outside M, 1 + lam inside M
    return ((pred - tgt) ** 2 * w).mean() / w.mean()


# =====================================================================================================================
# 5. Training (both stages)
#
#    One function trains both stages; the stage only decides the loss weight lambda (0 for L2, enh_lambda for W4).
#    - Data: one whole 3D volume per step (batch size 1), training cases in random order.
#    - Optimiser: Adam; learning rate with a linear warm-up, then constant, then an optional cosine decay to 0.
#    - Stabilisation: gradient-norm clipping and an exponential moving average (EMA) of the weights.
#    - Every eval_every steps: the EMA weights are evaluated on the validation cases; the checkpoint with the lowest
#      (unweighted) validation MSE is kept as best.pt, the newest state as latest.pt (w4lib/checkpoint.py).
#    - The W4 stage starts from the last L2 state; any stage resumes from its own latest.pt after an interruption.
#    - Return value (process exit code): 0 = max_steps reached, 3 = stopped by max_hours (run again to resume),
#      2 = the loss became NaN / infinite.
# =====================================================================================================================

def train(a):
    """Command `w4.py train --stage l2|w4`: train one stage.

    Steps:
      1. choose the loss weight lambda from the stage, seed the random generators, check the data folders;
      2. build the case lists (training, and validation for choosing best.pt) and stop if either is empty;
      3. W4 only: check the saved masks (check_masks) and copy the last L2 state as the starting point;
      4. build the model, its EMA copy and the optimiser, and resume from latest.pt if it exists;
      5. loop over the training data until max_steps (or max_hours): set the learning rate, compute the L2 or W4
         loss, update the weights and the EMA, and evaluate / save at every eval_every steps.

    Args:
        a: the resolved settings (w4lib.config.parse with --stage l2 or --stage w4).
    Returns:
        exit code (0 finished, 3 stopped by max_hours, 2 NaN loss).
    """
    # ---- 1. stage, seeds, data folders ------------------------------------------------------------------------------
    lam = a.enh_lambda if a.stage == "w4" else 0.0         # the only difference between the two stages
    if a.seed is not None:
        random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True     # faster matmul / conv
    need = {"train": ("src", "tgt", "mask")} if a.overfit else {"train": ("src", "tgt"), "val": ("src", "tgt", "mask")}
    S = Store(a, need)                                     # stops early if a needed folder is missing

    # ---- 2. case lists --------------------------------------------------------------------------------------------
    train_cases = S.cases("train")
    if a.overfit:                                          # smoke test: train and validate on the first N cases
        train_cases = train_cases[: a.overfit]
    val_split, val_cases = ("train", train_cases) if a.overfit else ("val", S.sel_cases())   # overfit: validate on train
    if not train_cases:
        raise SystemExit(f"no training cases (split 'train') in {a.split_csv}")
    if not val_cases:
        raise SystemExit(f"no validation cases (split 'val' in {a.split_csv}" + (f", sel_csv {a.sel_csv}" if a.sel_csv else "")
                         + "): best.pt cannot be chosen. Add validation cases, or use --overfit N to validate on training cases.")

    # ---- 3. W4: masks and starting point --------------------------------------------------------------------------
    if lam > 0:
        check_masks(a, S, train_cases)                     # W4 reads M: it must match the current settings
    lp = checkpoint.prepare(a)                             # W4: starts from the last L2 state
    print(f"{a.task_name} {a.stage}  lambda {lam}  train {len(train_cases)}  selection {val_split} {len(val_cases)}", flush=True)

    # ---- 4. model, EMA, optimiser, resume -------------------------------------------------------------------------
    model = build_model(a.grad_ckpt).cuda()
    ema = copy.deepcopy(model).eval().requires_grad_(False)   # EMA copy: never trained directly, only averaged
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    print(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M", flush=True)
    step, best = checkpoint.resume(lp, model, ema, opt, lam)  # (0, inf) for a new run
    if step >= a.max_steps:                                # this stage has already finished
        print("TRAIN_STOP already at step", step, flush=True); return 0

    @torch.no_grad()
    def evaluate():
        """Evaluate the EMA weights on the validation cases.

        Returns (mean MSE, mean MAE) over the cases. The MSE (whole volume, unweighted, the same for both stages)
        chooses best.pt. The MAE is only logged: it is computed inside the mask (or the head, mae_region) and scaled
        to a readable unit (mae_scale / mae_unit, e.g. Hounsfield units for CT).
        """
        mse = mae = 0.0
        for c in val_cases:
            x, y, m = (t[None].cuda() for t in Volumes(S, val_split, ("src", "tgt", "mask"), [c])[0])
            p = forward(ema, x).clamp(-1, 1)               # predictions are clamped to the valid intensity range
            region = (x > -0.98) if a.mae_region == "head" else (m > 0.5)
            mse += F.mse_loss(p, y).item(); mae += (p - y).abs()[region].mean().item() * a.mae_scale
        return mse / len(val_cases), mae / len(val_cases)

    # ---- 5. training loop -----------------------------------------------------------------------------------------
    keys = ("src", "tgt", "enh") if lam > 0 else ("src", "tgt")             # W4 also loads M
    loader = torch.utils.data.DataLoader(Volumes(S, "train", keys, train_cases), batch_size=1, shuffle=True,
                                         num_workers=a.workers, pin_memory=True, drop_last=True,
                                         persistent_workers=a.workers > 0)
    rec = checkpoint.Recorder(a, model, lam)               # writes curve.csv / run.json and saves checkpoints
    t_start, t_last, run_loss, n_loss = time.time(), time.time(), 0.0, 0
    done = False
    while not done:                                        # one pass of the loader = one epoch; repeat until done
        for batch in loader:
            x, y = batch[0].cuda(non_blocking=True), batch[1].cuda(non_blocking=True)
            lr = a.lr * min(1.0, (step + 1) / a.warmup)                            # linear warm-up
            if a.decay_start and step >= a.decay_start:                            # cosine decay to 0
                lr = a.lr * 0.5 * (1 + math.cos(math.pi * min(1.0, (step - a.decay_start) / a.decay_steps)))
            for g in opt.param_groups: g["lr"] = lr
            if lam > 0:
                loss = weighted_l2(forward(model, x), y, batch[2].cuda(non_blocking=True), lam)    # W4
            else:
                loss = F.mse_loss(forward(model, x), y)                                            # L2
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip); opt.step()   # clip the gradient norm, update
            ema_update(ema, model, a.ema)
            step += 1; run_loss += loss.item(); n_loss += 1
            if not np.isfinite(loss.item()):              # diverged: stop without saving
                print("NAN_LOSS at step", step, flush=True); return 2
            hours = (time.time() - t_start) / 3600
            if step % a.eval_every == 0 or step >= a.max_steps or hours >= a.max_hours:
                sps = (time.time() - t_last) / n_loss      # seconds per training step since the last evaluation
                vm, va = evaluate()
                rec.write(step, run_loss / n_loss, vm, va, sps, hours)          # curve.csv + console line
                best = rec.save(step, model, ema, opt, vm, best)               # latest.pt, best.pt if improved
                run_loss, n_loss, t_last = 0.0, 0, time.time()
                if step >= a.max_steps or hours >= a.max_hours:
                    done = True; break
    rec.close(step)
    print("TRAIN_STOP step", step, "best val MSE", best, flush=True)
    return 0 if step >= a.max_steps else 3


# =====================================================================================================================
# 6. Inference
#
#    The trained network (EMA weights) is applied to the source volume of every case of the requested splits.
#    Only the source images are read; M is not used. Each prediction is clamped to [-1, 1], cropped back to the
#    case's own (x, y, z) grid (the padding added for the network is removed) and saved as float16:
#      <root>/<work>/aux/<split>/<name>/<case>.npy
#    Each output folder also holds source.json: which checkpoint (path, SHA-256 hash, step) produced the files and
#    which cases it has written. Predictions are reused only for those cases, so an output folder never mixes
#    predictions of two checkpoints, even when a run is interrupted.
# =====================================================================================================================

def _file_sha256(path):
    """SHA-256 hash of a file, read in 16 MB blocks. Identifies a checkpoint by its content, not by its name."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def _write_source(od, source, done):
    """Write source.json: the checkpoint description plus the sorted list of cases already written by it.

    Called after every finished case. The file is written to .tmp and then renamed, so an interruption can never
    leave a half-written source.json.
    """
    sj = os.path.join(od, "source.json")
    json.dump(dict(source, files=sorted(done)), open(sj + ".tmp", "w"), indent=1); os.replace(sj + ".tmp", sj)


def _check_source(od, source, overwrite):
    """Decide which existing predictions in an output folder may be reused.

    Rules:
      - Only cases listed in source.json as written by this same checkpoint file (same SHA-256) are reused;
        every other case is computed again. Therefore an interrupted --overwrite can never leave predictions of an
        older checkpoint behind as if they were new.
      - Without --overwrite, a folder that holds predictions of another (or an unrecorded) checkpoint is refused.
      - With --overwrite, nothing is reused: all cases are recomputed.

    Args:
        od:        the output folder.
        source:    {"checkpoint": path, "sha256": hash, "step": step} of the checkpoint used now.
        overwrite: the --overwrite flag.
    Returns:
        set of case names whose existing prediction may be kept.
    """
    sj = os.path.join(od, "source.json")
    has_preds = any(f.endswith(".npy") for f in os.listdir(od))
    old = json.load(open(sj)) if os.path.exists(sj) else None
    same = old is not None and old["sha256"] == source["sha256"]
    if has_preds and not overwrite and not same:
        raise SystemExit(f"{od} holds predictions from {old['checkpoint'] if old else 'an unrecorded checkpoint'}, "
                         f"not {source['checkpoint']}. Use another --name, or --overwrite to recompute all of them.")
    done = set() if overwrite or not same else set(old.get("files", []))
    _write_source(od, source, done)                        # the folder now belongs to this checkpoint
    return done


def predict(a):
    """Command `w4.py predict`: write the predictions of one checkpoint for the requested splits.

    Args (from the command line, besides the task settings):
        --ckpt       checkpoint file (absolute, relative to the current folder, or relative to <root>/<work>);
        --name       name of the output folder under aux/<split>/;
        --splits     comma-separated splits, default "val,test";
        --n          only the first N cases per split (smoke test);
        --overwrite  recompute predictions that already exist.
    Returns:
        exit code 0.
    """
    S = Store(a, {sp: ("src",) for sp in a.splits.split(",")})     # inference reads the source images only
    ckpt = a.ckpt if os.path.isabs(a.ckpt) or os.path.exists(a.ckpt) else os.path.join(a.work, a.ckpt)
    net, ck = load_ema(ckpt)
    source = {"checkpoint": os.path.abspath(ckpt), "sha256": _file_sha256(ckpt), "step": ck["step"]}
    for sp in a.splits.split(","):
        cl = S.cases(sp)[: a.n] if a.n else S.cases(sp)
        if not cl:                                         # split not present in the split file: nothing to do
            continue
        od = S.aux_dir(sp, a.name); os.makedirs(od, exist_ok=True)
        done = _check_source(od, source, a.overwrite)
        IL = InferLog(os.path.join(a.runs, "infer_logs", f"{a.name}_{sp}.json"), a, net)   # per-case timing
        ds = Volumes(S, sp, ("src",), cl)
        with torch.no_grad():
            for i, c in enumerate(cl):
                po = os.path.join(od, c + ".npy")
                if c in done and os.path.exists(po):           # written by this same checkpoint: reuse
                    continue
                with IL.case(c):
                    p = forward(net, ds[i][0][None].cuda()).clamp(-1, 1)[0, 0].cpu().numpy()   # (z, x, y), padded
                # back to the case's own (x, y, z) grid, float16; write to .tmp, then rename
                np.save(po + ".tmp.npy", unpad(from_net(p), S.shape(sp, c)).astype(np.float16)); os.replace(po + ".tmp.npy", po)
                done.add(c); _write_source(od, source, done)   # record the finished case immediately
        IL.close()
        print("PREDICT_DONE", a.task_name, a.name, sp, len(cl), "step", ck["step"], flush=True)
    return 0


# =====================================================================================================================
# Command line
#
#    python w4.py mask    --task NAME [--procs P]                          -> make_masks
#    python w4.py train   --task NAME --stage l2|w4                        -> train
#    python w4.py predict --task NAME --ckpt FILE --name NAME [--splits val,test] [--n N] [--overwrite] -> predict
#    Every setting of configs/<task>.yaml (and w4lib/config.py) can be overridden as --key value.
#    The return value of each command becomes the process exit code (used by run.sh to retry or stop).
# =====================================================================================================================

def main(argv):
    """Dispatch the sub-command (mask / train / predict) and return its exit code."""
    if not argv or argv[0] not in ("mask", "train", "predict"):
        raise SystemExit("usage: python w4.py mask|train|predict --task NAME [options]   (see the docstring)")
    cmd, rest = argv[0], argv[1:]
    if cmd == "mask":
        a = config.parse(lambda ap: ap.add_argument("--procs", type=int, default=8), stage_required=False, argv=rest)
        make_masks(a); return 0
    if cmd == "train":
        return train(config.parse(argv=rest))

    def extra(ap):                                         # options that only `predict` has
        ap.add_argument("--ckpt", required=True)
        ap.add_argument("--name", required=True)
        ap.add_argument("--splits", default="val,test")
        ap.add_argument("--n", type=int, default=0, help="first N cases per split (smoke test)")
        ap.add_argument("--overwrite", action="store_true", help="recompute predictions that already exist")
    return predict(config.parse(extra, stage_required=False, argv=rest))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
