"""Task 1.7 – GTS, LOO-3 and cold protocols -> data/processed/{ds}/splits/{protocol}/{stage}/ (plan 2.2)."""
import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from recsys.data import sequences, stats
from recsys.utils.io import load_cfg, processed

STAGES = ["meta", "val", "test"]
INF = 1 << 62


class Ctx:
    def __init__(self, ds):
        self.ds, self.cfg, self.out = ds, load_cfg(ds), processed(ds)
        self.inter = pd.read_parquet(self.out / "interactions.parquet")
        self.items = pd.read_parquet(self.out / "items.parquet")
        self.T = np.load(self.out / "embeddings/item_content_bge-m3.npy")
        self.n_items = int(self.items.item_idx.max())
        self.max_len = int(self.cfg["max_len"])
        self.cfg_hash = hashlib.sha1(json.dumps(self.cfg, sort_keys=True, default=str).encode()).hexdigest()[:10]


def _w(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def finalize(ctx: Ctx, protocol: str, stage: str, fit: pd.DataFrame, target: pd.DataFrame, exclude_extra=None,
             seq_users=None) -> dict:
    """Write every file of one (protocol, stage). `fit` is the ONLY source of statistics."""
    d = ctx.out / "splits" / protocol / stage
    fit = fit.sort_values(["user_idx", "seq_pos"]).reset_index(drop=True)
    ist = stats.item_stats(fit, ctx.n_items)
    ust = stats.user_stats(fit, ist, ctx.items)
    n_fit = fit.groupby("user_idx").size()
    if len(target):
        t = target.copy()
        nf = t.user_idx.map(n_fit).fillna(0)
        t["user_type"] = pd.Categorical(np.where(nf >= 5, "warm", np.where(nf > 0, "sparse", "natural_cold")),
                                        categories=["warm", "sparse", "natural_cold"])
        t["target_pop_group"] = t.item_idx.map(ist.set_index("item_idx").pop_group).astype("category")
    else:
        t = target
    fit_items = fit.groupby("user_idx").item_idx.agg(list)
    ex_users = np.unique(t.user_idx) if len(t) else np.array([], "int32")
    ex = pd.DataFrame({"user_idx": ex_users.astype("int32")})
    ex["items"] = [list(map(int, fit_items.get(u, []))) for u in ex_users]
    if exclude_extra is not None:
        ex["items"] = [sorted(set(a) | set(map(int, exclude_extra.get(u, [])))) for u, a in zip(ex.user_idx, ex["items"])]
    idx, val, C = stats.neighbors(fit, ctx.T, ctx.n_items)
    _w(fit, d / "fit.parquet"); _w(t, d / "target.parquet"); _w(ex, d / "exclude.parquet")
    _w(ist, d / "item_stats.parquet"); _w(ust, d / "user_stats.parquet")
    _w(stats.graph_edges(fit), d / "graph_edges.parquet")
    _w(sequences.seq_train(fit, ctx.max_len), d / "seq_train.parquet")
    su = seq_users if seq_users is not None else (ex_users[np.isin(ex_users, n_fit.index)] if len(ex_users) else [])
    _w(sequences.seq_eval(fit, su, ctx.max_len), d / "seq_eval.parquet")
    np.savez_compressed(d / "item_neighbors.npz", nbr_idx=idx, nbr_sim=val, cooc_data=C.data, cooc_indices=C.indices,
                        cooc_indptr=C.indptr, cooc_shape=np.array(C.shape))
    files = sorted(p for p in d.iterdir() if p.name != "manifest.json")
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ctx.out, check=False).stdout.strip() or None
    except OSError:
        commit = None
    man = {"created_at": datetime.now(timezone.utc).isoformat(), "git_commit": commit, "config_hash": ctx.cfg_hash,
           "files": {p.name: {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                              "rows": pq.ParquetFile(p).metadata.num_rows if p.suffix == ".parquet" else None}
                     for p in files}}
    (d / "manifest.json").write_text(json.dumps(man, indent=1))
    wt = t[t.user_type == "warm"] if len(t) else t
    s = {"n_fit": len(fit), "n_fit_users": int(fit.user_idx.nunique()), "n_target_rows": len(t),
         "n_target_users": int(t.user_idx.nunique()) if len(t) else 0,
         "n_warm_users": int(wt.user_idx.nunique()) if len(t) else 0,
         "n_sparse_users": int(t[t.user_type == "sparse"].user_idx.nunique()) if len(t) else 0,
         "n_natural_cold_users": int(t[t.user_type == "natural_cold"].user_idx.nunique()) if len(t) else 0,
         "target_pop_group": t.target_pop_group.value_counts().to_dict() if len(t) else {}}
    print(f"  {protocol}/{stage}: {s}")
    return s


def _gain(df):
    return df.assign(gain=df.gain.astype("int8"))


def split_gts(ctx: Ctx):
    q = ctx.cfg["gts_quantiles"]
    cuts = [int(ctx.inter.ts.quantile(x)) for x in q]
    bounds = {"meta": (cuts[0], cuts[1]), "val": (cuts[1], cuts[2]), "test": (cuts[2], INF)}
    res = {}
    for st, (lo, hi) in bounds.items():
        fit = ctx.inter[ctx.inter.ts < lo]
        tg = ctx.inter[(ctx.inter.label == "pos") & (ctx.inter.ts >= lo) & (ctx.inter.ts < hi)].sort_values(["user_idx", "ts", "seq_pos"])
        tg = tg[["user_idx", "item_idx", "rating", "gain", "ts"]].copy()
        tg["is_first_in_window"] = ~tg.duplicated("user_idx")
        # G4: fit strictly before window start
        assert fit.ts.max() < lo <= tg.ts.min()
        res[st] = finalize(ctx, "gts", st, fit, tg)
    meta = {"protocol": "gts", "dataset": ctx.ds, "seed": ctx.cfg["seed"], "quantiles": q,
            "cutoffs": {"T1": cuts[0], "T2": cuts[1], "T3": cuts[2]}, "min_pos_per_user": ctx.cfg["min_pos_per_user"],
            "label_weights": ctx.cfg["label_weights"], "max_len": ctx.max_len, "stats": res}
    (ctx.out / "splits/gts/split_meta.json").write_text(json.dumps(meta, indent=1, default=str))


def split_loo(ctx: Ctx):
    inter = ctx.inter
    pos = inter[inter.label == "pos"]
    rank = {"meta": 3, "val": 2, "test": 1}      # pos_rank_from_end of target
    res = {}
    for st, k in rank.items():
        tg = pos[pos.pos_rank_from_end == k][["user_idx", "item_idx", "rating", "gain", "ts", "seq_pos"]].copy()
        tg["is_first_in_window"] = True
        cut = tg.set_index("user_idx").seq_pos
        fit = inter[inter.seq_pos < inter.user_idx.map(cut)]
        assert (fit.user_idx.isin(cut.index)).all()
        res[st] = finalize(ctx, "loo", st, fit, tg.drop(columns="seq_pos"))
    meta = {"protocol": "loo", "dataset": ctx.ds, "seed": ctx.cfg["seed"], "min_pos_per_user": ctx.cfg["min_pos_per_user"],
            "label_weights": ctx.cfg["label_weights"], "max_len": ctx.max_len, "stats": res}
    (ctx.out / "splits/loo/split_meta.json").write_text(json.dumps(meta, indent=1, default=str))


def split_cold(ctx: Ctx, frac=0.10, n_obs_list=(0, 1, 3, 5)):
    return _cold_core(ctx, ctx.inter, "cold", ctx.cfg["seed"], frac, n_obs_list)


def split_cold_dev(ctx: Ctx, frac=0.10, n_obs_list=(0, 1, 3, 5)):
    """Development twin of the cold protocol (`splits/cold_dev`), used to tune cold-start components without touching
    the cold targets.  Universe = events strictly before the GTS meta cut T1 (nothing after meta's fit), minus every
    entity of the real cold split (its cold items / cold users never appear), users with >= 10 positives left.
    Entities are re-drawn with seed+1; `pos_rank_from_end` is recomputed inside this universe."""
    real = ctx.out / "splits/cold"
    assert (real / "cold_items.parquet").exists(), "build the real cold split first"
    T1 = int(ctx.inter.ts.quantile(ctx.cfg["gts_quantiles"][0]))
    bad_i = pd.read_parquet(real / "cold_items.parquet").item_idx.to_numpy()
    bad_u = pd.read_parquet(real / "cold_users.parquet").user_idx.to_numpy()
    inter = ctx.inter[(ctx.inter.ts < T1) & ~ctx.inter.item_idx.isin(bad_i) & ~ctx.inter.user_idx.isin(bad_u)].copy()
    npos = inter[inter.label == "pos"].groupby("user_idx").size()
    inter = inter[inter.user_idx.isin(npos.index[npos >= 10])].copy()
    pos = inter.label == "pos"
    inter["pos_rank_from_end"] = 0
    inter.loc[pos, "pos_rank_from_end"] = inter[pos].groupby("user_idx").cumcount(ascending=False) + 1
    assert inter.ts.max() < T1
    return _cold_core(ctx, inter, "cold_dev", ctx.cfg["seed"] + 1, frac, n_obs_list)


def _cold_core(ctx: Ctx, inter: pd.DataFrame, protocol: str, seed: int, frac, n_obs_list):
    rng = np.random.default_rng(seed)
    items = ctx.items
    d = ctx.out / "splits" / protocol
    # ---- cold items: 10% of eval catalog, drawn from items with >=5 positives, stratified by 5 pop quantiles
    posn = inter[inter.label == "pos"].groupby("item_idx").size()
    elig = posn[posn >= 5]
    n_cat = int(items.in_eval_catalog[items.item_idx.isin(inter.item_idx.unique())].sum())
    n_ci = int(round(frac * n_cat))
    strat = pd.qcut(elig.rank(method="first"), 5, labels=False)
    ci = []
    for s in range(5):
        pool = elig.index[strat == s].to_numpy()
        ci += list(rng.choice(pool, size=int(round(n_ci * len(pool) / len(elig))), replace=False))
    I_cold = np.sort(np.array(ci, dtype="int32"))
    # ---- cold users: 10%, stratified by n_u quartile
    nu = inter.groupby("user_idx").size()
    st = pd.qcut(nu.rank(method="first"), 4, labels=False)
    uc = []
    for s in range(4):
        pool = nu.index[st == s].to_numpy()
        uc += list(rng.choice(pool, size=int(round(frac * len(pool))), replace=False))
    U_cold = np.sort(np.array(uc, dtype="int32"))
    rest = np.setdiff1d(nu.index.to_numpy(), U_cold)
    U_vw = np.sort(rng.choice(rest, size=int(round(frac * len(rest))), replace=False)).astype("int32")
    # ---- fit
    fit = inter[~inter.user_idx.isin(U_cold) & ~inter.item_idx.isin(I_cold)]
    last_pos = inter[(inter.label == "pos") & (inter.pos_rank_from_end == 1)].set_index("user_idx")
    vw_cut = last_pos.loc[U_vw, "seq_pos"]
    fit = fit[~(fit.user_idx.isin(U_vw) & (fit.seq_pos >= fit.user_idx.map(vw_cut).fillna(1 << 30)))]
    vw_t = last_pos.loc[U_vw].reset_index()[["user_idx", "item_idx", "rating", "gain", "ts"]]
    vw_t["is_first_in_window"] = True
    # item-cold targets: warm users (not cold, not val_warm) x cold items rated >=4
    warm_u = np.setdiff1d(rest, U_vw)
    tci = inter[inter.user_idx.isin(warm_u) & inter.item_idx.isin(I_cold) & (inter.label == "pos")]
    tci = tci[["user_idx", "item_idx", "rating", "gain", "ts"]].assign(is_first_in_window=False)
    seen_cold = inter[inter.user_idx.isin(warm_u) & inter.item_idx.isin(I_cold) & (inter.label != "pos")]
    extra = seen_cold.groupby("user_idx").item_idx.agg(list).to_dict()
    # ---- cold users
    gen = items.set_index("item_idx").genres; dirs = items.set_index("item_idx").directors
    cu_rows, hist_rows, tcu_rows, ex_cu = [], [], [], {}
    for u, g in inter[inter.user_idx.isin(U_cold)].groupby("user_idx"):
        g = g.sort_values("seq_pos")
        pos5 = g[g.label == "pos"].head(5)
        end = int(pos5.seq_pos.iloc[-1])
        gc = pd.Series([x for i in pos5.item_idx for x in gen[i]]).value_counts()
        dc = pd.Series([x for i in pos5.item_idx for x in dirs[i]]).value_counts()
        cu_rows.append(dict(user_idx=int(u), onboarding_items=pos5.item_idx.astype("int32").tolist(),
                            declared_genres=gc.index[:3].tolist(), declared_directors=dc[dc >= 2].index.tolist(),
                            n_u_stratum=int(st[u])))
        for n in n_obs_list:
            h = g.head(n)
            hist_rows.append(dict(user_idx=int(u), n_obs=n, history_items=h.item_idx.astype("int32").tolist(),
                                  history_ratings=h.rating.astype("int8").tolist()))
        after = g[(g.seq_pos > end) & (g.label == "pos")].head(20)
        ex_cu[int(u)] = g[g.seq_pos <= end].item_idx.tolist()
        for r in after.itertuples():
            tcu_rows.append(dict(user_idx=int(u), item_idx=int(r.item_idx), rating=int(r.rating), gain=int(r.gain)))
    tcu = pd.DataFrame(tcu_rows)
    tcu["rank_after_onboarding"] = (tcu.groupby("user_idx").cumcount() + 1).astype("int16")
    # fit-time statistics come only from `fit`; main stage = test with cold-item target; val_warm kept alongside
    s = finalize(ctx, protocol, "test", fit, tci, exclude_extra=extra,
                 seq_users=np.union1d(tci.user_idx.unique(), U_vw))
    _w(pd.DataFrame({"item_idx": I_cold}), d / "cold_items.parquet")
    _w(pd.DataFrame(cu_rows), d / "cold_users.parquet")
    _w(tci, d / "target_cold_item.parquet")
    _w(tcu.astype({"user_idx": "int32", "item_idx": "int32", "rating": "int8", "gain": "int8"}), d / "target_cold_user.parquet")
    _w(pd.DataFrame(hist_rows), d / "cold_user_history.parquet")
    _w(vw_t, d / "val_warm_target.parquet")
    _w(pd.DataFrame({"user_idx": list(ex_cu), "items": list(ex_cu.values())}), d / "exclude_cold_user.parquet")
    # G10: cold entities never in fit
    assert not fit.user_idx.isin(U_cold).any() and not fit.item_idx.isin(I_cold).any()
    meta = {"protocol": protocol, "dataset": ctx.ds, "seed": seed, "n_cold_items": len(I_cold),
            "n_cold_users": len(U_cold), "n_val_warm_users": len(U_vw),
            "n_target_cold_item": len(tci), "n_cold_item_users": int(tci.user_idx.nunique()),
            "n_target_cold_user": len(tcu), "n_cold_users_with_target": int(tcu.user_idx.nunique()),
            "n_obs_list": list(n_obs_list), "stats": {"test": s}}
    (d / "split_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    print("  cold:", {k: v for k, v in meta.items() if k.startswith("n_")})


def run(ds, protocols):
    ctx = Ctx(ds)
    for p in protocols:
        print(f"[{ds}] {p}")
        {"gts": split_gts, "loo": split_loo, "cold": split_cold, "cold_dev": split_cold_dev}[p](ctx)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", nargs="+", default=["ml-1m"])
    ap.add_argument("--protocols", nargs="+", default=["gts", "loo", "cold", "cold_dev"])
    a = ap.parse_args()
    for d in a.ds:
        run(d, a.protocols)
