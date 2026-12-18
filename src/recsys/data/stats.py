"""Task 1.8 – per-stage statistics. EVERY function here must only receive `fit` of the stage (plan 2.2.6)."""
import numpy as np
import pandas as pd
from scipy import sparse

DAY = 86400


def item_stats(fit: pd.DataFrame, n_items: int) -> pd.DataFrame:
    idx = np.arange(1, n_items + 1, dtype="int32")
    g = fit.groupby("item_idx")
    pop = g.size().reindex(idx, fill_value=0).astype("int32")
    pos = fit[fit.label == "pos"].groupby("item_idx").size().reindex(idx, fill_value=0).astype("int32")
    max_ts = int(fit.ts.max())
    rec = fit[fit.ts >= max_ts - 30 * DAY].groupby("item_idx").size().reindex(idx, fill_value=0).astype("int32")
    df = pd.DataFrame({"item_idx": idx, "pop": pop.values, "pop_pos": pos.values})
    df["log_pop"] = np.log1p(df["pop"]).astype("float32")
    df["recent_pop_30d"] = rec.values
    df["mean_rating"] = g.rating.mean().reindex(idx).values.astype("float32")
    df["first_ts_in_fit"] = g.ts.min().reindex(idx).values
    order = df.sort_values(["pop", "item_idx"], ascending=[False, True]).item_idx.to_numpy()
    rank = np.empty(n_items + 1, dtype="int32"); rank[order] = np.arange(1, n_items + 1)
    df["pop_rank"] = rank[df.item_idx.to_numpy()]
    # Head/Mid/Tail by share of interactions: head = smallest prefix reaching 20%, tail = smallest suffix
    # reaching 20% (among pop>0); pop==0 -> 'cold'.
    p = df.set_index("item_idx").loc[order, "pop"].to_numpy().astype(float)
    tot = p.sum()
    before = np.cumsum(p) - p
    nz = p > 0
    suf = np.cumsum(p[::-1])[::-1] - p
    grp = np.where(before / tot < 0.2, "head", np.where(nz & (suf / tot < 0.2), "tail", "mid"))
    grp = np.where(nz, grp, "cold")
    m = pd.Series(grp, index=order)
    df["pop_group"] = pd.Categorical(m.reindex(df.item_idx).values, categories=["head", "mid", "tail", "cold"])
    return df


def user_stats(fit: pd.DataFrame, istats: pd.DataFrame, items: pd.DataFrame) -> pd.DataFrame:
    grp = istats.set_index("item_idx").pop_group
    f = fit[["user_idx", "item_idx", "rating", "ts", "label"]].copy()
    g = f.groupby("user_idx")
    df = pd.DataFrame({
        "n_u": g.size(), "n_pos": f[f.label == "pos"].groupby("user_idx").size(),
        "n_neutral": f[f.label == "neutral"].groupby("user_idx").size(),
        "n_neg": f[f.label == "neg"].groupby("user_idx").size(),
        "mean_rating": g.rating.mean(), "std_rating": g.rating.std(),
        "last_ts": g.ts.max(), "first_ts": g.ts.min()}).fillna({"n_pos": 0, "n_neutral": 0, "n_neg": 0, "std_rating": 0})
    for c in ["n_u", "n_pos", "n_neutral", "n_neg"]:
        df[c] = df[c].astype("int32")
    df["log_n_u"] = np.log1p(df.n_u).astype("float32")
    pos = f[f.label == "pos"].copy()
    pos["is_tail"] = (pos.item_idx.map(grp) == "tail")
    df["tail_ratio"] = pos.groupby("user_idx").is_tail.mean().reindex(df.index).fillna(0).astype("float32")
    gen = items.set_index("item_idx").genres
    ent = {}
    for u, its in pos.groupby("user_idx").item_idx:
        c = pd.Series([x for i in its for x in gen[i]]).value_counts(normalize=True).to_numpy()
        ent[u] = float(-(c * np.log(c)).sum()) if len(c) else 0.0
    df["genre_entropy"] = pd.Series(ent).reindex(df.index).fillna(0).astype("float32")
    for c in ["mean_rating", "std_rating"]:
        df[c] = df[c].astype("float32")
    return df.reset_index()[["user_idx", "n_u", "n_pos", "n_neutral", "n_neg", "log_n_u", "mean_rating",
                             "std_rating", "genre_entropy", "tail_ratio", "last_ts", "first_ts"]]


def graph_edges(fit: pd.DataFrame) -> pd.DataFrame:
    e = fit[fit.label == "pos"][["user_idx", "item_idx", "w"]].reset_index(drop=True)
    return e.astype({"user_idx": "int32", "item_idx": "int32", "w": "float32"})


def cooc_matrix(fit: pd.DataFrame, n_items: int, window: int = 5) -> sparse.csr_matrix:
    pos = fit[fit.label == "pos"].sort_values(["user_idx", "seq_pos"])
    u, i = pos.user_idx.to_numpy(), pos.item_idx.to_numpy()
    rows, cols = [], []
    for k in range(1, window):
        ok = u[k:] == u[:-k]
        rows.append(i[:-k][ok]); cols.append(i[k:][ok])
    r, c = np.concatenate(rows), np.concatenate(cols)
    M = sparse.coo_matrix((np.ones(len(r), dtype="float32"), (r, c)), shape=(n_items + 1, n_items + 1)).tocsr()
    return (M + M.T).tocsr()


def neighbors(fit: pd.DataFrame, T: np.ndarray, n_items: int, k: int = 20, lam: float = 0.5):
    """Top-k neighbours per item: lam*cos(t_i,t_j) + (1-lam)*cooc_norm (lam=1 if item has no cooc)."""
    C = cooc_matrix(fit, n_items)
    ci = np.asarray(C.sum(1)).ravel()
    d = sparse.diags(1.0 / np.sqrt(np.maximum(ci, 1)))
    Cn = (d @ C @ d).toarray().astype("float32")
    S = T @ T.T
    has = (ci > 0)[:, None]
    S = np.where(has, lam * S + (1 - lam) * Cn, S).astype("float32")
    S[:, 0] = -np.inf; S[0, :] = -np.inf
    np.fill_diagonal(S, -np.inf)
    idx = np.argpartition(-S, k, axis=1)[:, :k]
    val = np.take_along_axis(S, idx, 1)
    o = np.argsort(-val, axis=1)
    idx, val = np.take_along_axis(idx, o, 1).astype("int32"), np.take_along_axis(val, o, 1).astype("float32")
    idx[0], val[0] = 0, 0
    return idx, val, C
