"""Task 4.1 – candidate union of the three frozen branches (D-021) + candidate recall.

For every (protocol, stage) the branches are refit on that stage's `fit` with the FROZEN configs
(artifacts/topk/{model}/{protocol}_config.json), the union of their top-100 lists is built and scored
(`artifacts/scores/{model}/{protocol}_{stage}_cand.parquet`, `artifacts/reranker/{protocol}/candidates_{stage}.parquet`).
The refit is compared with the frozen top-100 artifact (agreement printed; artifacts/topk is never overwritten).
Candidate recall is computed on meta/val ONLY (results/candidate_recall_{ds}_{protocol}.csv); the test stage is built without reading
its target (CLAUDE.md rule 2).
  python scripts/build_candidates.py --ds ml-1m [--protocol gts loo] [--stages meta val test]"""
import argparse
import json
import time

import pandas as pd

from recsys.eval.runner import registry
from recsys.fusion.candidates import BRANCHES, agreement_with_topk, build_stage, candidate_recall, write_stage
from recsys.utils.io import ROOT, processed

ap = argparse.ArgumentParser()
ap.add_argument("--ds", default="ml-1m")
ap.add_argument("--protocol", nargs="+", default=["gts", "loo"])
ap.add_argument("--stages", nargs="+", default=["meta", "val", "test"])
ap.add_argument("--M", type=int, default=100)
a = ap.parse_args()
R = registry()
art = ROOT / "artifacts"
for p in a.protocol:
    recall_path = ROOT / f"results/candidate_recall_{a.ds}_{p}.csv"          # one file per protocol (parallel-safe)
    cfgs = {n: json.loads((art / "topk" / n / f"{p}_config.json").read_text()) for n in BRANCHES}
    for st in a.stages:
        d = processed(a.ds) / "splits" / p / st
        t0 = time.time()
        models = {n: R[n][0](**cfgs[n]["cfg"]).fit(d) for n in BRANCHES}
        cand = build_stage(models, d, a.M)
        write_stage(cand, art, p, st)
        print(f"[{p}/{st}] users={cand.user_idx.nunique()} rows={len(cand)} mean_union={len(cand) / cand.user_idx.nunique():.1f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        for n, short in BRANCHES.items():
            ag = agreement_with_topk(cand, short, art / "topk" / n / f"{p}_{st}.parquet", a.M)
            print(f"    vs frozen topk {n}: identical users {ag['identical_share']:.4f}, mean overlap {ag['mean_overlap']:.4f}", flush=True)
        if st == "test":
            continue                                   # no recall on the test target
        rec = candidate_recall(cand, pd.read_parquet(d / "target.parquet"), st).assign(dataset=a.ds, protocol=p)
        old = pd.read_csv(recall_path) if recall_path.exists() else pd.DataFrame()
        if len(old):
            old = old[old.stage != st]
        pd.concat([old, rec], ignore_index=True).to_csv(recall_path, index=False)
        print(rec[rec.M == a.M].round(4).to_string(index=False), flush=True)
