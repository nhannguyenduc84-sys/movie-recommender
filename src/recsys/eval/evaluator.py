"""Task 2.1 – full-ranking evaluator. Input = topk file + stage target only (plan 4.2).

Multi-target formula (GTS-all): Recall@K = hits / min(K, |T_u|); NDCG@K uses binary gain with IDCG over
min(K, |T_u|); NDCG@K_gain uses graded gain (rating 5 -> 2, 4 -> 1) with ideal ordering of the user's targets.
MAP@K = sum_{hit ranks r<=K} Precision@r / min(K, |T_u|). Group recall (`Recall@20_head` …) counts only targets whose
`target_pop_group` equals the group and divides by min(K, |T_u,g|); users without a target in the group are skipped.
Coverage/APLT/Gini are over the top-10 lists of the evaluated users; catalog = `in_eval_catalog` items.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

KS = (10, 20)


def _gini(counts: np.ndarray) -> float:
    x = np.sort(counts.astype("float64"))
    n, s = len(x), x.sum()
    if s == 0:
        return 0.0
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * s))


def metrics_from_arrays(users, items, target: pd.DataFrame, catalog: np.ndarray, pop_group: np.ndarray, ks=KS,
                        groups=("head", "mid", "tail", "cold")):
    """users [U], items [U,>=max(ks)] top lists; target columns user_idx,item_idx,gain,target_pop_group.
    -> (summary dict, per_user DataFrame). Users are exactly `users`; every one must have >=1 target."""
    users = np.asarray(users); items = np.asarray(items)
    U, L = items.shape
    n_items1 = len(catalog)
    row_of = pd.Series(np.arange(U), index=users)
    t = target[target.user_idx.isin(users)]
    trow = row_of.reindex(t.user_idx).to_numpy()
    tkey = trow.astype("int64") * n_items1 + t.item_idx.to_numpy("int64")
    o = np.argsort(tkey); tkey = tkey[o]
    tgain = t.gain.to_numpy("int64")[o]
    tgrp = t.target_pop_group.astype(str).to_numpy()[o] if "target_pop_group" in t else None
    n_t = np.bincount(trow, minlength=U)
    assert (n_t > 0).all(), "every evaluated user needs a target"
    ikey = np.arange(U, dtype="int64")[:, None] * n_items1 + items.astype("int64")
    pos = np.searchsorted(tkey, ikey).clip(max=len(tkey) - 1)
    hit = tkey[pos] == ikey                                      # (U, L)
    gain_at = np.where(hit, tgain[pos], 0)
    disc = 1.0 / np.log2(np.arange(2, L + 2))
    pu = {"n_targets": n_t.astype("int16")}
    for K in ks:
        h = hit[:, :K]; nh = h.sum(1); den = np.minimum(K, n_t)
        pu[f"Recall@{K}"] = nh / den
        idcg = np.cumsum(disc)[den - 1]
        pu[f"NDCG@{K}"] = (h * disc[:K]).sum(1) / idcg
        # graded gain: ideal = the user's targets sorted by gain desc, truncated at K
        pu[f"NDCG@{K}_gain"] = (gain_at[:, :K] * disc[:K]).sum(1) / _ideal_gain(tkey, tgain, n_items1, U, K, disc)
        pu[f"Precision@{K}"] = nh / K
        prec_at = np.cumsum(h, 1) / np.arange(1, K + 1)
        pu[f"MAP@{K}"] = (prec_at * h).sum(1) / den
        first = np.where(h.any(1), h.argmax(1) + 1, 0)
        pu[f"MRR@{K}"] = np.where(first > 0, 1.0 / np.maximum(first, 1), 0.0)
    pdf = pd.DataFrame({"user_idx": users.astype("int32"), **{k: (v if k == "n_targets" else v.astype("float32")) for k, v in pu.items()}})
    S = {k: float(pdf[k].mean()) for k in pdf.columns if k not in ("user_idx", "n_targets")}
    S["n_users"] = int(U)
    # beauty / diversity @10
    top10 = items[:, :10]
    cnt = np.bincount(top10.ravel(), minlength=n_items1)
    cat_ids = np.flatnonzero(catalog)
    S["Coverage@10"] = float((cnt[cat_ids] > 0).mean())
    S["Gini@10"] = _gini(cnt[cat_ids])
    S["APLT@10"] = float((pop_group[top10] == "tail").mean())
    # group recall@20
    if tgrp is not None:
        K = 20 if 20 in ks else ks[-1]
        for g in groups:
            m = tgrp == g
            if not m.any():
                S[f"Recall@{K}_{g}"] = float("nan"); continue
            trow_s = (tkey[m] // n_items1).astype("int64")
            n_g = np.bincount(trow_s, minlength=U)
            # a target counts as hit if its key is in the top-K list
            keyset = ikey[:, :K].ravel()
            ok = np.isin(tkey[m], keyset)
            hit_g = np.bincount(trow_s[ok], minlength=U)
            us = n_g > 0
            S[f"Recall@{K}_{g}"] = float((hit_g[us] / np.minimum(K, n_g[us])).mean())
            S[f"n_users_{g}"] = int(us.sum())
    return S, pdf


def _ideal_gain(tkey, tgain, n_items1, U, K, disc):
    rows = tkey // n_items1
    out = np.zeros(U)
    order = np.lexsort((-tgain, rows))
    r_s, g_s = rows[order], tgain[order]
    start = np.searchsorted(r_s, np.arange(U))
    rank = np.arange(len(r_s)) - start[r_s]
    m = rank < K
    np.add.at(out, r_s[m], g_s[m] * disc[rank[m]])
    return np.where(out > 0, out, 1.0)


def evaluate(topk_path: Path, split_dir: Path, ks=KS, variant: str = "all", user_type: str | None = "warm"):
    """-> (summary dict, per_user DataFrame). variant: 'all' targets | 'next' (first target per user in window)."""
    split_dir = Path(split_dir)
    tk = pd.read_parquet(topk_path)
    users = tk.user_idx.to_numpy()
    items = np.stack(tk["items"].to_numpy())
    return evaluate_arrays(users, items, split_dir, ks, variant, user_type)


def evaluate_arrays(users, items, split_dir: Path, ks=KS, variant="all", user_type="warm", target: pd.DataFrame | None = None):
    split_dir = Path(split_dir)
    ds_dir = split_dir.parents[2]
    tg = target if target is not None else pd.read_parquet(split_dir / "target.parquet")
    if user_type is not None and "user_type" in tg:
        tg = tg[tg.user_type.astype(str) == user_type]
    if variant == "next":
        tg = tg[tg.is_first_in_window]
    elif variant != "all":
        raise ValueError(variant)
    st = pd.read_parquet(split_dir / "item_stats.parquet")
    it = pd.read_parquet(ds_dir / "items.parquet", columns=["item_idx", "in_eval_catalog"])
    n1 = int(it.item_idx.max()) + 1
    catalog = np.zeros(n1, bool); catalog[it.item_idx[it.in_eval_catalog]] = True
    pg = np.full(n1, "cold", dtype=object); pg[st.item_idx.to_numpy()] = st.pop_group.astype(str).to_numpy()
    users = np.asarray(users); items = np.asarray(items)
    keep = np.isin(users, tg.user_idx.unique())
    return metrics_from_arrays(users[keep], items[keep], tg, catalog, pg, ks)
