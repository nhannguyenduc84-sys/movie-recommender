"""Tune / validate the cold-start components on the DEVELOPMENT twin of the cold protocol (`splits/cold_dev`), never on
the real cold targets.  Writes results/cold_dev_{item,user}_{ds}.csv.
  python scripts/tune_cold_dev.py --ds ml-1m [--what item user]"""
import argparse
import itertools
import json

import pandas as pd

from recsys.eval.cold import eval_cold_item, eval_cold_user, gated_scorer
from recsys.utils.io import ROOT, processed

ap = argparse.ArgumentParser()
ap.add_argument("--ds", default="ml-1m")
ap.add_argument("--what", nargs="+", default=["item", "user"], choices=["item", "user"])
a = ap.parse_args()
ds_dir = processed(a.ds); d = ds_dir / "splits/cold_dev/test"
sel = pd.read_csv(ROOT / f"results/baselines_{a.ds}_loo.csv")
sel = sel[(sel.stage == "val") & (sel.variant == "all")].set_index("model")

if "item" in a.what:
    from recsys.models.content_knn import BGEKNN
    from recsys.models.heuristic import MostPop, Random
    from recsys.models.lightgcn_ca import CALightGCN
    from recsys.models.mf_graph import LightGCN
    r = sel.loc["lightgcn_ca"]; base = {**json.loads(r.cfg), "epochs": int(r.best_epoch), "seed": 2026}
    models = {"random": Random(seed=2026), "mostpop": MostPop(), "bge_knn": BGEKNN(),
              "lightgcn": LightGCN(**{**json.loads(sel.loc["lightgcn"].cfg), "epochs": int(sel.loc["lightgcn"].best_epoch)}),
              "ca_v1_no_cold_sim": CALightGCN(**base, cold_sim=False), "ca_v2_p0.2": CALightGCN(**base),
              "ca_v2_p0.5": CALightGCN(**base, id_dropout=0.5), "ca_A2_no_id_dropout": CALightGCN(**base, id_dropout=0.0),
              "ca_A1_no_content": CALightGCN(**base, use_content=False)}
    rows = []
    for name, m in models.items():
        m.fit(d)
        for mode in ("only", "mixed"):
            S, _ = eval_cold_item(m, ds_dir, mode, protocol="cold_dev")
            rows.append({"model": name, "mode": mode, "n_users": S["n_users"], **{k: S[k] for k in ("Recall@20", "NDCG@20", "Recall@10")}})
            print(name, mode, round(S["Recall@20"], 4), round(S["NDCG@20"], 4), flush=True)
    pd.DataFrame(rows).to_csv(ROOT / f"results/cold_dev_item_{a.ds}.csv", index=False)

if "user" in a.what:
    grid = list(itertools.product([False, True], [0.0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8], [0.0, 0.15], [True, False]))

    def scorers(ix):
        return {f"gated={g}|w={w}|gamma={ga}|q0={q0}": gated_scorer(ix, w, g, gamma=ga, q0on=q0) for g, w, ga, q0 in grid}
    df = eval_cold_user(ds_dir, {"lam_pop": 0.8}, protocol="cold_dev", scorers=scorers)
    df.to_csv(ROOT / f"results/cold_dev_user_{a.ds}.csv", index=False)
    p = df.pivot(index="model", columns="n_obs", values="NDCG@20"); p["mean"] = p.mean(1)
    print(p.sort_values("mean", ascending=False).head(12).round(4).to_string())
    print(p.loc[["mostpop", "genre_pop", "rocchio"]].round(4).to_string())
