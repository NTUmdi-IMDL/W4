"""Checkpoint and end-to-end tests (need torch). Run: python tests/test_pipeline.py
A. CPU: w4lib/checkpoint.py with a tiny model: best.pt only on improvement, latest.pt every save, keep/ hard links,
   resume (step, best), best reset when the loss changes (L2 state -> W4 stage), W4 run folder started from the L2 state.
B. GPU (skipped without CUDA): the full pipeline on a tiny random data set through the command line:
   w4.py mask -> train --stage l2 -> train --stage w4 (starts from the L2 state) -> predict (reuse / refuse checks)."""
import copy, os, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import numpy as np, torch
from w4lib import config, checkpoint

fails = 0


def check(name, ok):
    global fails
    print(("PASS " if ok else "FAIL ") + name, flush=True)
    fails += not ok


def cfg(root, stage, *extra):
    return config.parse(argv=["--task", "ct", "--stage", stage, "--root", root, "--work", f"{root}/work", "--src", "src",
                              "--tgt", "tgt", "--mask", "mask", "--split_csv", "splits/split.csv", *extra])


# ---- A. checkpoints (CPU) ------------------------------------------------------------------------------------------
root = tempfile.mkdtemp()
a = cfg(root, "l2", "--keep_every", "2")
model = torch.nn.Linear(3, 3); ema = copy.deepcopy(model); opt = torch.optim.Adam(model.parameters(), lr=1e-3)
lp = checkpoint.prepare(a)
rec = checkpoint.Recorder(a, model, lam=0.0)
best = rec.save(2, model, ema, opt, vm=0.5, best=float("inf")); rec.write(2, 1.0, 0.5, 0.1, 0.1, 0.0)
best = rec.save(4, model, ema, opt, vm=0.7, best=best); rec.write(4, 0.9, 0.7, 0.1, 0.1, 0.0)
rec.close(4)
ld = lambda p: torch.load(p, map_location="cpu", weights_only=False)
check("best.pt kept at the better step (2), latest.pt at step 4",
      best == 0.5 and ld(f"{a.out}/best.pt")["step"] == 2 and ld(lp)["step"] == 4)
check("keep/ copies every keep_every steps", all(os.path.exists(f"{a.out}/keep/step_{s:06d}.pt") for s in (2, 4)))
check("curve.csv: header + 2 rows", len(open(f"{a.out}/curve.csv").read().strip().splitlines()) == 3)
m2 = torch.nn.Linear(3, 3); e2 = copy.deepcopy(m2); o2 = torch.optim.Adam(m2.parameters(), lr=1e-3)
step, b = checkpoint.resume(lp, m2, e2, o2, lam=0.0)
check("resume L2: step 4, best 0.5, weights restored",
      step == 4 and b == 0.5 and torch.equal(m2.weight, model.weight))
a4 = cfg(root, "w4")                                              # init_from: l2 -> <runs>/l2/latest.pt
lp4 = checkpoint.prepare(a4)
step, b = checkpoint.resume(lp4, m2, e2, o2, lam=4.0)
check("W4 run starts from the L2 state (step 4) with best reset", os.path.exists(lp4) and step == 4 and b == float("inf"))

# ---- B. full pipeline (GPU) ----------------------------------------------------------------------------------------
if not torch.cuda.is_available():
    print("SKIP B: no CUDA")
else:
    rng = np.random.default_rng(0)
    root = tempfile.mkdtemp(); shape = (30, 26, 20)
    os.makedirs(f"{root}/splits")
    rows = ["case,split", "A,train", "B,train", "C,train", "V,val", "T,test"]
    open(f"{root}/splits/split.csv", "w").write("\n".join(rows) + "\n")
    for line in rows[1:]:
        c, sp = line.split(",")
        for k in ("src", "tgt", "mask"):
            os.makedirs(f"{root}/prep/{sp}/{k}", exist_ok=True)
        s_ = rng.uniform(-1, 1, shape).astype(np.float16)
        t_ = (0.6 * s_ + 0.1 * rng.normal(size=shape)).astype(np.float16); t_[4:8, 4:8, 4:8] += 0.7
        m_ = np.zeros(shape, np.uint8); m_[2:-2, 2:-2, 2:-2] = 1
        for k, v in (("src", s_), ("tgt", t_), ("mask", m_)):
            np.save(f"{root}/prep/{sp}/{k}/{c}.npy", v)
    base = ["--task", "ct", "--root", root, "--src", "src", "--tgt", "tgt", "--mask", "mask",
            "--split_csv", "splits/split.csv", "--workers", "0", "--grad_ckpt", "false"]

    def w4(*args, expect_ok=True):
        """Run one w4.py step. If a step that should succeed fails, show that step's own output and stop at once,
        so the real error is reported instead of a later 'file not found' in the next step."""
        r = subprocess.run([sys.executable, os.path.join(HERE, "w4.py"), *args, *base], capture_output=True, text=True)
        out = r.stdout + r.stderr
        if expect_ok and r.returncode != 0:
            check(f"w4.py {' '.join(args)}  (exit code {r.returncode})", False)
            print("---- output of the failed step (last 30 lines) ----")
            print("\n".join(out.strip().splitlines()[-30:]))
            print("----")
            print(f"{fails} FAILED (stopped at the first failed step)")
            sys.exit(1)
        return r.returncode, out

    rc, out = w4("mask", "--procs", "1")
    check("w4.py mask", rc == 0 and "ENH_DONE" in out and os.path.exists(f"{root}/unified/aux/train/enh/params.json"))
    rc, out = w4("train", "--stage", "l2", "--max_steps", "4", "--eval_every", "2", "--warmup", "2")
    check("w4.py train --stage l2 (4 steps)", rc == 0 and "lambda 0.0" in out and "TRAIN_STOP step 4" in out)
    rc, out = w4("train", "--stage", "w4", "--max_steps", "8", "--eval_every", "4", "--warmup", "2")
    w4p = f"{root}/unified/runs/w4/latest.pt"
    w4ck = torch.load(w4p, map_location="cpu", weights_only=False) if os.path.exists(w4p) else None
    check("w4.py train --stage w4 continues from L2 step 4 to 8 with lambda 4",
          w4ck is not None and "initialised from" in out and "resumed from step 4" in out and "lambda 4.0" in out
          and w4ck["step"] == 8 and w4ck["args"]["enh_lambda_used"] == 4.0)
    rc, out = w4("train", "--stage", "w4", "--max_steps", "8")
    check("finished stage is not trained again", rc == 0 and "already at step 8" in out)
    rc, out = w4("predict", "--ckpt", "runs/w4/latest.pt", "--name", "w4")
    p = f"{root}/unified/aux/val/w4/V.npy"
    check("w4.py predict writes val and test in the original grid",
          os.path.exists(p) and np.load(p).shape == shape and os.path.exists(f"{root}/unified/aux/test/w4/T.npy"))
    rc, out = w4("predict", "--ckpt", "runs/w4/latest.pt", "--name", "w4")
    check("predict again with the same checkpoint reuses the files", rc == 0)
    rc, out = w4("predict", "--ckpt", "runs/l2/latest.pt", "--name", "w4", expect_ok=False)     # must be refused
    check("predict with another checkpoint into the same folder is refused", rc != 0 and "holds predictions from" in out)

print("ALL PASS" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
