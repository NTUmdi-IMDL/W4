"""Checkpoints and the training curve for w4.train (bookkeeping only, no method logic).

<out>/latest.pt   full state (model, EMA, optimiser, step, best) saved at every evaluation; training resumes from it
<out>/best.pt     the state with the lowest (unweighted) validation MSE so far
<out>/keep/       optional copies every keep_every steps (hard links, no extra disk space)
<out>/curve.csv   one row per evaluation; <out>/run.json: run log (w4lib/runlog.py)
"""
import os, shutil
import torch
from .runlog import TrainLog


def prepare(a):
    """Create the run folder; for the W4 stage copy the L2 state as the starting point (once). Returns latest.pt."""
    os.makedirs(a.out, exist_ok=True)
    lp = os.path.join(a.out, "latest.pt")
    if a.init_from and not os.path.exists(lp):             # copy to .tmp, then rename: never a half-written latest.pt
        shutil.copyfile(a.init_from, lp + ".tmp"); os.replace(lp + ".tmp", lp)
        print("initialised from", a.init_from, flush=True)
    return lp


def resume(lp, model, ema, opt, lam):
    """Load latest.pt if it exists. Returns (step, best validation MSE). When the loss changes (L2 state loaded into the
    W4 stage) the best value is reset, so best.pt is chosen within this stage only."""
    step, best = 0, float("inf")
    if os.path.exists(lp):
        ck = torch.load(lp, map_location="cpu", weights_only=False)      # CPU first: a GPU copy would stay allocated
        model.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"])
        step, best = ck["step"], ck["best"]
        if ck["args"].get("enh_lambda_used", ck["args"].get("enh_lambda", 0)) != lam:
            best = float("inf")
        del ck
        print(f"resumed from step {step} (best val MSE {best:.5f})", flush=True)
    return step, best


class Recorder:
    """Writes curve.csv / run.json and saves the checkpoints at every evaluation."""

    def __init__(self, a, model, lam):
        self.a, self.lp = a, os.path.join(a.out, "latest.pt")
        cp = os.path.join(a.out, "curve.csv")
        self.log = open(cp, "a")
        if os.path.getsize(cp) == 0:
            self.log.write(f"step,train_loss,val_mse,val_mae_{a.mae_unit},sec_per_step,peak_gib,hours\n")
        self.RL = TrainLog(a.out, a, model)
        self.state_args = dict(vars(a), enh_lambda_used=lam)

    def write(self, step, train_loss, vm, va, sps, hours):
        a = self.a
        peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
        self.log.write(f"{step},{train_loss:.6f},{vm:.6f},{va:.4f},{sps:.3f},{peak:.1f},{hours:.2f}\n"); self.log.flush()
        print(f"step {step}  train {train_loss:.5f}  val MSE {vm:.5f}  val MAE {va:.4f} {a.mae_unit}  "
              f"{sps:.2f} s/step  peak {peak:.1f} GiB  {hours:.2f} h", flush=True)

    def save(self, step, model, ema, opt, vm, best):
        """Save latest.pt (and best.pt when vm improves). Returns the updated best validation MSE."""
        a, lp = self.a, self.lp
        state = dict(model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), step=step,
                     best=min(best, vm), args=self.state_args)
        if vm < best:
            best = vm; torch.save(state, os.path.join(a.out, "best.pt.tmp")); os.replace(os.path.join(a.out, "best.pt.tmp"), os.path.join(a.out, "best.pt"))
        torch.save(state, lp + ".tmp"); os.replace(lp + ".tmp", lp); self.RL.tick(step)
        if a.keep_every and step % a.keep_every == 0:     # hard link: latest.pt is replaced, never rewritten in place
            kd = os.path.join(a.out, "keep"); os.makedirs(kd, exist_ok=True)
            kp = os.path.join(kd, f"step_{step:06d}.pt")
            if not os.path.exists(kp): os.link(lp, kp)
        return best

    def close(self, step):
        self.RL.close(step)
