"""Task 3.7 – export the three branches (CA-LightGCN, SASRec-CL, Content-Rocchio) for every protocol x stage.

Each (protocol, stage) is refit on that stage's `fit` only, with the configuration selected on meta/val
(results/baselines_{ds}_{protocol}.csv, fixed epochs = the early-stopping epoch found on meta).  Writes the shared contract
artifacts/topk/{model}/{protocol}_{stage}.parquet (top-100, `exclude` masked).  NO metric is computed here, in particular
none against the test target (CLAUDE.md rule 2); `score(user, items)` of the fitted models feeds the Phase-4 candidate scores.
  python scripts/export_branches.py --ds ml-1m [--protocol gts loo] [--stages meta val test] [--models ...]"""
import argparse
import json

import pandas as pd

from recsys.eval.export import export_topk
from recsys.eval.runner import registry
from recsys.utils.io import ROOT, processed

BRANCHES = ["lightgcn_ca", "sasrec_cl", "content_rocchio"]
ap = argparse.ArgumentParser()
ap.add_argument("--ds", default="ml-1m")
ap.add_argument("--protocol", nargs="+", default=["gts", "loo"])
ap.add_argument("--stages", nargs="+", default=["meta", "val", "test"])
ap.add_argument("--models", nargs="+", default=BRANCHES, choices=BRANCHES)
ap.add_argument("--seed", type=int, default=2026)
a = ap.parse_args()
R = registry()
for p in a.protocol:
    sel = pd.read_csv(ROOT / f"results/baselines_{a.ds}_{p}.csv")
    sel = sel[(sel.stage == "val") & (sel.variant == "all")].set_index("model")
    for name in a.models:
        cls = R[name][0]; r = sel.loc[name]; cfg = json.loads(r.cfg)
        if "seed" in cls.DEFAULTS:
            cfg["seed"] = a.seed
        if pd.notna(r.best_epoch):
            cfg["epochs"] = int(r.best_epoch)
        out = ROOT / "artifacts/topk" / name
        for st in a.stages:
            d = processed(a.ds) / "splits" / p / st
            m = cls(**cfg).fit(d)
            export_topk(m, d, out / f"{p}_{st}.parquet")
            print(f"exported {name} {p}/{st}", flush=True)
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{p}_config.json").write_text(json.dumps({"model": name, "protocol": p, "cfg": cfg, "seed": a.seed}, indent=1))
