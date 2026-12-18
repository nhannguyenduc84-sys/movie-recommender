"""Tasks 3.2 / 3.6 – cold-item (KB4) and cold-user (KB1) evaluation on the `cold` protocol.

The cold protocol trains once (splits/cold/test), so its targets are test-like: every configuration below is FIXED
beforehand from the LOO tuning (results/baselines_{ds}_loo.csv, selected on meta/val) and evaluated exactly once;
nothing is chosen on these numbers.  Ablation rows (A1/A2) are reported, not selected.
  python scripts/run_cold.py --ds ml-1m [--what item user]"""
import argparse
import json

import pandas as pd

from recsys.eval.cold import eval_cold_item, eval_cold_user
from recsys.utils.io import ROOT, processed

ap = argparse.ArgumentParser()
ap.add_argument("--ds", default="ml-1m")
ap.add_argument("--what", nargs="+", default=["item", "user"], choices=["item", "user"])
ap.add_argument("--seed", type=int, default=2026)
a = ap.parse_args()
ds_dir = processed(a.ds); d = ds_dir / "splits/cold/test"
sel = pd.read_csv(ROOT / f"results/baselines_{a.ds}_loo.csv")
sel = sel[(sel.stage == "val") & (sel.variant == "all")].set_index("model")


def cfg_of(name, **over):
    r = sel.loc[name]; c = json.loads(r.cfg)
    if pd.notna(r.best_epoch):
        c["epochs"] = int(r.best_epoch)
    return {**c, **over}


if "item" in a.what:
    from recsys.models.content_knn import BGEKNN
    from recsys.models.heuristic import MostPop, Random
    from recsys.models.lightgcn_ca import CALightGCN
    from recsys.models.mf_graph import LightGCN
    models = {"random": Random(seed=a.seed), "mostpop": MostPop(), "bge_knn": BGEKNN(),
              "lightgcn": LightGCN(**cfg_of("lightgcn", seed=a.seed)),
              "lightgcn_ca": CALightGCN(**cfg_of("lightgcn_ca", seed=a.seed)),
              "lightgcn_ca_A2_no_id_dropout": CALightGCN(**cfg_of("lightgcn_ca", seed=a.seed, id_dropout=0.0)),
              "lightgcn_ca_A1_no_content": CALightGCN(**cfg_of("lightgcn_ca", seed=a.seed, use_content=False))}
    rows = []
    for name, m in models.items():
        m.fit(d)
        for mode in ("only", "mixed"):
            S, _ = eval_cold_item(m, ds_dir, mode)
            rows.append({"model": name, "mode": mode, "n_users": S["n_users"], "seed": a.seed,
                         **{k: S[k] for k in ("Recall@10", "Recall@20", "NDCG@10", "NDCG@20", "MRR@10", "Coverage@10")}})
            print(name, mode, {k: round(rows[-1][k], 4) for k in ("Recall@20", "NDCG@20")}, flush=True)
    n_cold = len(pd.read_parquet(ds_dir / "splits/cold/cold_items.parquet"))
    df = pd.DataFrame(rows); df["random_recall20_expected"] = df["mode"].map({"only": 20 / n_cold}).fillna(float("nan"))
    df.to_csv(ROOT / f"results/cold_item_{a.ds}.csv", index=False)

if "user" in a.what:
    hp_tuned = {k: v for k, v in cfg_of("content_rocchio").items() if k in ("lam_pop", "gamma")}
    out = []
    for tag, hp in (("plan_default", {}), ("meta_tuned", hp_tuned)):
        df = eval_cold_user(ds_dir, hp)
        df.insert(0, "hp", tag); df["hp_values"] = json.dumps(hp); out.append(df)
        print(tag, hp)
        print(df.pivot(index="model", columns="n_obs", values="NDCG@20").round(4), flush=True)
    pd.concat(out).to_csv(ROOT / f"results/cold_user_{a.ds}.csv", index=False)
