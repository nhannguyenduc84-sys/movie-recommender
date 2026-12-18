"""Seed robustness on the VAL stage (never test): refit the configs selected on meta/val with several seeds (epochs fixed)
and compare branch vs baseline with a paired user-level bootstrap.  Writes results/seeds_{ds}_{protocol}.csv (per seed)
and results/seeds_{ds}_{protocol}_summary.csv (mean/std + paired differences).  Only val artifacts are written, to
artifacts/topk/{model}/{protocol}_val_s{seed}.parquet.
  python scripts/run_seeds.py --ds ml-1m --protocol loo gts [--seeds 2026 2027 ...]"""
import argparse
import json

import numpy as np
import pandas as pd

from recsys.eval.evaluator import evaluate
from recsys.eval.export import export_topk
from recsys.eval.runner import registry
from recsys.utils.io import ROOT, processed

PAIRS = [("lightgcn_ca", "lightgcn"), ("sasrec_cl", "sasrec"), ("sasrec_cl", "sasrec_cl_b0")]
MODELS = ["lightgcn", "lightgcn_ca", "sasrec", "sasrec_cl", "sasrec_cl_b0"]
ap = argparse.ArgumentParser()
ap.add_argument("--ds", default="ml-1m")
ap.add_argument("--protocol", nargs="+", default=["loo", "gts"])
ap.add_argument("--seeds", nargs="+", type=int, default=[2026, 2027, 2028, 2029, 2030])
ap.add_argument("--boot", type=int, default=2000)
a = ap.parse_args()
R = registry()
for p in a.protocol:
    sel = pd.read_csv(ROOT / f"results/baselines_{a.ds}_{p}.csv")
    sel = sel[(sel.stage == "val") & (sel.variant == "all")].set_index("model")
    d = processed(a.ds) / "splits" / p / "val"
    rows, per_user = [], {}
    for name in MODELS:
        cls = R[name][0]; r = sel.loc[name]; cfg = json.loads(r.cfg); cfg["epochs"] = int(r.best_epoch)
        pu_all = []
        for sd in a.seeds:
            m = cls(**{**cfg, "seed": sd}).fit(d)
            tp = ROOT / "artifacts/topk" / name / f"{p}_val_s{sd}.parquet"
            export_topk(m, d, tp)
            S, pu = evaluate(tp, d)
            rows.append({"protocol": p, "model": name, "seed": sd, **{k: S[k] for k in ("NDCG@20", "Recall@20", "NDCG@10", "Coverage@10", "Recall@20_tail")}})
            pu_all.append(pu.set_index("user_idx")["NDCG@20"])
            print(p, name, sd, round(S["NDCG@20"], 4), flush=True)
        per_user[name] = pd.concat(pu_all, axis=1).mean(1)
    df = pd.DataFrame(rows); df.to_csv(ROOT / f"results/seeds_{a.ds}_{p}.csv", index=False)
    g = df.groupby("model")[["NDCG@20", "Recall@20", "Coverage@10", "Recall@20_tail"]].agg(["mean", "std"])
    g.columns = [f"{x}_{y}" for x, y in g.columns]
    rng = np.random.default_rng(0)
    out = g.reset_index()
    for A, B in PAIRS:
        diff = (per_user[A] - per_user[B].reindex(per_user[A].index)).to_numpy()
        bs = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(a.boot)])
        out.loc[out.model == A, f"paired_vs_{B}"] = f"{diff.mean():+.4f} [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]"
    out.to_csv(ROOT / f"results/seeds_{a.ds}_{p}_summary.csv", index=False)
    print(out.round(4).to_string(), flush=True)
