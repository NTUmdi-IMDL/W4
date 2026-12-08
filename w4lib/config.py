"""Task configuration: shared defaults <- configs/<task>.yaml <- configs/<task>.local.yaml <- stage block <- command line.

w4.py takes --task NAME (a file in configs/) and, for training, --stage l2|w4. Any key in DEFAULTS can be overridden on the
command line as --key value (e.g. --max_steps 100 --root /path/to/data). Values may use $ENV / ~ expansion.
configs/<task>.local.yaml (optional, not tracked by git) holds machine-specific values such as the data root.
The method hyper-parameters (lambda, lr, EMA, network) live here only, so all tasks share one recipe.
"""
import argparse, os
import yaml

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DEFAULTS = dict(
    # ---- method: the same for every task ------------------------------------------------------------------------
    enh_lambda=4.0,             # W4 weight: w = 1 + enh_lambda * M (the L2 stage always uses 0)
    enh_pct=98.0,               # M = residuals at or above this percentile (top 2 %), positive only
    enh_region="mask",          # region of the linear fit for M: mask | mask_dilate5 (set per task)
    lr=1e-4, warmup=1000, ema=0.999, clip=1.0,   # Adam learning rate, warm-up steps, EMA decay, gradient clipping
    # ---- schedule: set per stage in configs/<task>.yaml -----------------------------------------------------------
    max_steps=1000, decay_start=0, decay_steps=10000,   # decay_start = 0: constant learning rate after the warm-up
    init_from="",               # W4 stage: "l2" = start from the last L2 state
    # ---- data -----------------------------------------------------------------------------------------------------
    root="",                    # dataset root (layout in w4lib/data.py); usually set in configs/<task>.local.yaml
    split_csv="splits/split.csv",        # columns case, split; relative to root
    src="src", tgt="tgt", mask="mask",   # sub-folder names under prep/<split>/
    sel_csv="",                 # cases used to choose best.pt (relative to root); "" = all validation cases
    # ---- running and logging: no effect on the method ----------------------------------------------------------------
    seed=42, workers=4, grad_ckpt=True,  # grad_ckpt: gradient checkpointing (less GPU memory, same result)
    eval_every=2000, keep_every=0, max_hours=1000.0, overfit=0,   # overfit N: smoke test on N training cases
    final="latest",             # checkpoint used for the predictions: latest | best
    mae_region="mask", mae_scale=1.0, mae_unit="norm",   # logged val MAE: region (mask | head), scale and unit
    work="unified", runs="runs", out="",   # outputs go to <root>/<work>/{aux,runs}; prep/ and splits/ are only read
)

STAGES = ("l2", "w4")


def _expand(v):
    return os.path.expanduser(os.path.expandvars(v)) if isinstance(v, str) else v


def _typed(default):
    if isinstance(default, bool):
        return lambda s: s.lower() in ("1", "true", "yes", "y")
    if default is None:
        return str
    return type(default)


def parse(extra=None, stage_required=True, default_stage=None, argv=None):
    """Returns an argparse.Namespace with every DEFAULTS key resolved. `extra(ap)` may add script-specific flags."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, help="name of a file in configs/ (without .yaml) or a path")
    ap.add_argument("--stage", choices=STAGES, default=default_stage, required=stage_required and default_stage is None)
    for k, v in DEFAULTS.items():
        ap.add_argument(f"--{k}", type=_typed(v), default=None)
    if extra:
        extra(ap)
    a = ap.parse_args(argv)
    path = a.task if a.task.endswith(".yaml") else os.path.join(HERE, "configs", a.task + ".yaml")
    cfg = yaml.safe_load(open(path, encoding="utf-8"))
    stages = cfg.pop("stages", {}) or {}
    local = path[:-5] + ".local.yaml"
    if os.path.exists(local):                  # machine-specific overrides (data root, folder names, ...)
        loc = yaml.safe_load(open(local, encoding="utf-8")) or {}
        for s, v in (loc.pop("stages", {}) or {}).items():
            stages[s] = dict(stages.get(s) or {}, **(v or {}))
        cfg.update(loc)
    unknown = set(cfg) - set(DEFAULTS) - {"task", "description"}
    for s in stages.values():
        unknown |= set(s or {}) - set(DEFAULTS)
    if unknown:
        raise SystemExit(f"{path}: unknown keys {sorted(unknown)}")
    merged = dict(DEFAULTS)
    merged.update({k: v for k, v in cfg.items() if k in DEFAULTS})
    if a.stage:
        merged.update(stages.get(a.stage) or {})
    for k in DEFAULTS:
        if getattr(a, k) is not None:
            merged[k] = getattr(a, k)
    for k, v in merged.items():
        setattr(a, k, _expand(v))
    a.task_name = cfg.get("task", os.path.splitext(os.path.basename(path))[0])
    if not a.root:
        raise SystemExit("root is empty: set it in configs/<task>.local.yaml or pass --root")
    a.work = a.work if os.path.isabs(a.work) else os.path.join(a.root, a.work)
    a.runs = a.runs if os.path.isabs(a.runs) else os.path.join(a.work, a.runs)
    if a.stage and not a.out:
        a.out = os.path.join(a.runs, a.stage)
    if a.init_from in STAGES:                  # stage name -> that stage's latest state
        a.init_from = os.path.join(a.runs, a.init_from, "latest.pt")
    return a


if __name__ == "__main__":        # shell helper: python -m w4lib.config --task ct --stage w4 --get final
    import sys
    i = sys.argv.index("--get"); key = sys.argv[i + 1]
    print(getattr(parse(argv=sys.argv[1:i] + sys.argv[i + 2:], stage_required=False), key))
