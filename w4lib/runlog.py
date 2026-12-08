"""Run logging for reproducibility (not needed to understand the method). Every training / inference run writes a JSON
next to its outputs: command line, all resolved config values, host, GPU, torch/CUDA versions, SHA-256 of every code and config file,
parameter count and timing.
Training:  rl = TrainLog(out_dir, args, model); rl.tick(step) at every checkpoint save; rl.close(step) at the end
Inference: il = InferLog(json_path, args, model); with il.case(name): ...; il.close()"""
import datetime, glob, hashlib, json, os, platform, socket, statistics, sys, time
from contextlib import contextmanager

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repository root
ENV_KEYS = ("CUDA_VISIBLE_DEVICES", "PYTORCH_CUDA_ALLOC_CONF")


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def _write(path, d):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(d, f, indent=1, default=str)
    os.replace(tmp, path)


def code_hashes():
    fs = sorted(glob.glob(f"{HERE}/*.py") + glob.glob(f"{HERE}/w4lib/*.py") + glob.glob(f"{HERE}/configs/*.yaml")
                + glob.glob(f"{HERE}/meddpm/diffusion_model/*.py") + glob.glob(f"{HERE}/*.sh"))
    return {os.path.relpath(p, HERE): hashlib.sha256(open(p, "rb").read()).hexdigest()[:16] for p in fs}


def env_info():
    import torch
    d = {"host": socket.gethostname(), "python": platform.python_version(), "torch": torch.__version__,
         "cuda": torch.version.cuda, "env": {k: os.environ.get(k) for k in ENV_KEYS if os.environ.get(k)}}
    if torch.cuda.is_available():
        d["gpu"] = torch.cuda.get_device_name(0)
        d["gpu_mem_gib"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
    return d


def count_params(model):
    ps = list(model.parameters())
    return {"total": int(sum(p.numel() for p in ps)), "trainable": int(sum(p.numel() for p in ps if p.requires_grad))}


def _base(args, model):
    d = {"argv": sys.argv, "args": vars(args) if args is not None and hasattr(args, "__dict__") else args,
         "code_sha256": code_hashes(), **env_info()}
    if model is not None:
        d["params"] = count_params(model)
    return d


class TrainLog:
    def __init__(self, out, args, model, name="run.json"):
        import torch
        self.path = os.path.join(out, name); self.t0 = time.time()
        old = json.load(open(self.path)) if os.path.exists(self.path) else {}
        self.d = {**old, **_base(args, model)}
        self.d.setdefault("segments", []).append({"start": now(), "end": None, "hours": 0.0, "first_step": None, "last_step": None})
        self.seg = self.d["segments"][-1]
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        self._flush(None)

    def _flush(self, step, final=False):
        import torch
        s = self.seg; s["end"] = now(); s["hours"] = round((time.time() - self.t0) / 3600, 4)
        if step is not None:
            if s["first_step"] is None: s["first_step"] = step
            s["last_step"] = step
        s["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None
        segs = self.d["segments"]
        self.d["total_train_hours"] = round(sum(x["hours"] for x in segs), 4)
        self.d["final_step"] = s["last_step"]
        self.d["peak_gib"] = max([x.get("peak_gib") or 0 for x in segs])
        done_steps = sum((x["last_step"] or 0) - (x["first_step"] or 0) for x in segs if x["first_step"] is not None)
        if done_steps > 0:
            self.d["sec_per_step"] = round(self.d["total_train_hours"] * 3600 / done_steps, 3)
        self.d["status"] = "finished" if final else "running"
        _write(self.path, self.d)

    def tick(self, step):
        self._flush(step)

    def close(self, step):
        self._flush(step, final=True)
        print(f"RUNLOG {self.path}: {self.d['total_train_hours']:.2f} h, params {self.d.get('params')}", flush=True)


class InferLog:
    def __init__(self, path, args, model):
        import torch
        self.path = path; self.d = {**_base(args, model), "start": now(), "cases": {}}
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    @contextmanager
    def case(self, name):
        import torch
        cuda = torch.cuda.is_available()
        if cuda: torch.cuda.synchronize()
        t = time.time()
        yield
        if cuda: torch.cuda.synchronize()
        self.d["cases"][name] = round(time.time() - t, 3)

    def close(self):
        import torch
        v = list(self.d["cases"].values())
        self.d.update(end=now(), n=len(v), total_sec=round(sum(v), 2), mean_sec=round(statistics.mean(v), 3) if v else None,
                      sd_sec=round(statistics.stdev(v), 3) if len(v) > 1 else 0.0,
                      peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None)
        _write(self.path, self.d)
        print(f"INFERLOG {self.path}: n={len(v)} {self.d['mean_sec']} ± {self.d['sd_sec']} s/case", flush=True)
