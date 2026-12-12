"""Mean, SD and paired two-sided Wilcoxon signed-rank test of every method against a reference method (W4 in the paper).

Each --csv is a per-case file written by one of the metric scripts (same cases for all methods). Only cases present
in every file are used. No multiple-comparison correction (as in the paper).

Usage:
  python evaluation/stats.py --csv Med-DDPM results/a.csv --csv VolDiT results/b.csv --csv JiR results/c.csv \
      --csv W4 results/w4.csv --ref W4 --metrics mae psnr ssim [--region HN] --out results/stats.csv
"""
import argparse, os
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", nargs=2, action="append", metavar=("NAME", "CSV"), required=True)
    ap.add_argument("--ref", default="W4"); ap.add_argument("--metrics", nargs="+", default=["mae", "psnr", "ssim"])
    ap.add_argument("--region", default=None, help="keep only rows with this value in the `region` column")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    T = {n: pd.read_csv(p, dtype={"case": str}).set_index("case") for n, p in a.csv}
    if a.region:
        T = {n: t[t.region == a.region] for n, t in T.items()}
    cs = sorted(set.intersection(*[set(t.index) for t in T.values()]))
    out = []
    for met in a.metrics:
        r = T[a.ref].loc[cs, met].to_numpy(float)
        for n, t in T.items():
            x = t.loc[cs, met].to_numpy(float)
            p = 1.0 if n == a.ref else float(wilcoxon(x, r).pvalue)
            out.append({"n": len(cs), "metric": met, "method": n, "mean": x.mean(), "sd": x.std(ddof=1), "p_vs_ref": p})
    o = pd.DataFrame(out)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    o.to_csv(a.out, index=False)
    print(o.to_string(index=False))
