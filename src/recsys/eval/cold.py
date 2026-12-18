"""Tasks 3.2 / 3.6 – cold-start evaluation on the `cold` protocol (plan 2.2.4).

The cold protocol trains ONCE (directory `splits/cold/test`), so its targets are test-like: configurations must be
fixed beforehand (from the LOO/GTS meta/val tuning) and each configuration is evaluated once; nothing here is selected.

* cold-item (KB4): users = warm users with a cold-item target; ranking *only inside I_cold* ("only") or inside
  I_cold ∪ warm items the user has not seen ("mixed").  Targets = (u, i in I_cold, rating >= 4).
* cold-user (KB1): per cold user and n_obs in {0,1,3,5}.  Declared preferences = top-3 genres (+ repeated directors) of
  the 5 onboarding positives; history = first n_obs events; target = up to 20 positives after the onboarding;
  everything the user already rated (`exclude_cold_user`) is masked."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from recsys.eval.evaluator import KS, metrics_from_arrays
from recsys.eval.export import rank_topk
from recsys.models.content_rocchio import ContentIndex, genre_pop


def _pop_group(d: Path, n1: int) -> np.ndarray:
    st = pd.read_parquet(d / "item_stats.parquet")
    pg = np.full(n1, "cold", dtype=object); pg[st.item_idx.to_numpy()] = st.pop_group.astype(str).to_numpy()
    return pg


def _summ(S, extra):
    keys = ["Recall@10", "Recall@20", "NDCG@10", "NDCG@20", "MRR@10", "Coverage@10", "APLT@10"]
    return {**extra, "n_users": S["n_users"], **{k: S.get(k) for k in keys}}


# ------------------------------------------------------------------ cold-item (KB4) -------------------------------
def eval_cold_item(model, ds_dir: Path, mode: str = "only", batch: int = 256, ks=KS, protocol: str = "cold"):
    """model: fitted Recommender on splits/cold/test. mode in {'only','mixed'}."""
    base = Path(ds_dir) / "splits" / protocol; d = base / "test"
    tg = pd.read_parquet(base / "target_cold_item.parquet")
    cold = pd.read_parquet(base / "cold_items.parquet").item_idx.to_numpy()
    users = np.sort(tg.user_idx.unique()).astype("int32")
    ex = pd.read_parquet(d / "exclude.parquet").set_index("user_idx")["items"]
    cat = model.data.catalog; n1 = len(cat)
    is_cold = np.zeros(n1, bool); is_cold[cold] = True
    cand = is_cold if mode == "only" else (is_cold | cat)
    items = []
    for a in range(0, len(users), batch):
        u = users[a:a + batch]
        s = model.score_all(u); s[:, ~cand] = -np.inf
        for r, uid in enumerate(u):
            s[r, np.asarray(ex.loc[uid], "int64")] = -np.inf
        items.append(rank_topk(s, max(ks))[0])
    items = np.concatenate(items)
    S, pu = metrics_from_arrays(users, items, tg, cand, _pop_group(d, n1), ks)
    return S, pu


# ------------------------------------------------------------------ cold-user (KB1) -------------------------------
def cold_user_scorers(ix: ContentIndex, stage_dir: Path, hp: dict | None = None):
    """name -> fn(prefs, hist_items, hist_ratings, exclude, k) -> top-k item array (all fit-only statistics)."""
    hp = {"alpha": 1.0, "beta": 0.75, "gamma": 0.15, "lam_pop": 0.05, **(hp or {})}
    st = pd.read_parquet(Path(stage_dir) / "item_stats.parquet").set_index("item_idx")
    n1 = len(ix.T)
    logp = st.log_pop.reindex(range(n1), fill_value=0).to_numpy()
    ix.set_pop(logp)
    pos_cnt = st.pop_pos.reindex(range(n1), fill_value=0).to_numpy().astype("float64")

    def split(hi, hr):
        hi, hr = np.asarray(hi, "int64"), np.asarray(hr)
        p = hr >= 4
        return hi[p], np.where(hr[p] == 5, 1.0, 0.6), hi[hr <= 2]

    def rocchio(use_hist=True, lam=hp["lam_pop"], beta=hp["beta"], gamma=hp["gamma"], q0on=True, filt=False):
        def f(prefs, hi, hr, ex, k):
            p, w, n = split(hi, hr) if use_hist else ([], [], [])
            q = ix.query(ix.q0(prefs) if q0on else None, p, w, n, hp["alpha"], beta, gamma)
            s = ix.score(q, lam)
            filters = {"genres": prefs.get("genres"), "directors": prefs.get("directors")} if filt else None
            return ix.rank(s, ex, filters, k, use_filter=filt)[0]
        return f

    def mostpop(prefs, hi, hr, ex, k):
        return ix.rank(pos_cnt, ex, None, k, use_filter=False)[0]

    def gpop(prefs, hi, hr, ex, k):
        return genre_pop(ix, list(prefs.get("genres") or []), k, ex, pos_cnt)

    def bge_knn(prefs, hi, hr, ex, k):
        return rocchio(q0on=False, lam=0.0, gamma=0.0)(prefs, hi, hr, ex, k) if len(hi) else mostpop(prefs, hi, hr, ex, k)

    return {"mostpop": mostpop, "genre_pop": gpop, "bge_knn": bge_knn,
            "rocchio": rocchio(), "rocchio_filter": rocchio(filt=True),
            "rocchio_no_pop": rocchio(lam=0.0), "rocchio_q0_only": rocchio(use_hist=False),
            "rocchio_no_neg": rocchio(gamma=0.0), "rocchio_hist_only": rocchio(q0on=False)}


def gated_scorer(ix: ContentIndex, w: float, gate: bool, alpha=1.0, beta=0.75, gamma=0.15, q0on=True, bonus=2.0):
    """Branch-3 score used from 3.5 on:  s = pop_norm + w * z(cos(q, t_i)) [+ bonus * 1(item shares >= 1 declared genre)].
    z = catalog z-score of the cosine (so `w` is comparable across queries), pop_norm in [0,1] from the stage fit.
    gate=True reproduces Genre-Pop at w=0 and lets content re-rank inside / outside the declared genres."""
    cm = ix.catalog

    def f(prefs, hi, hr, ex, k):
        hi, hr = np.asarray(hi, "int64"), np.asarray(hr)
        p = hr >= 4
        q = ix.query(ix.q0(prefs) if q0on else None, hi[p], np.where(hr[p] == 5, 1.0, 0.6), hi[hr <= 2], alpha, beta, gamma)
        n = np.linalg.norm(q)
        sc = ix.pop.astype("float64").copy()
        if n > 1e-9 and w > 0:
            c = (ix.T @ q) / n
            sc += w * (c - c[cm].mean()) / max(float(c[cm].std()), 1e-9)
        if gate and prefs.get("genres"):
            G = set(prefs["genres"])
            sc += bonus * np.array([bool(G & g) for g in ix.genres])
        return ix.rank(sc, ex, None, k, use_filter=False)[0]
    return f


def eval_cold_user(ds_dir: Path, hp: dict | None = None, k: int = 20, names: list[str] | None = None, ks=KS,
                   protocol: str = "cold", scorers=None):
    base = Path(ds_dir) / "splits" / protocol; d = base / "test"
    ix = ContentIndex(ds_dir)
    sc = cold_user_scorers(ix, d, hp)
    if scorers is not None:
        sc = {**sc, **scorers(ix)} if callable(scorers) else {**sc, **scorers}
    cu = pd.read_parquet(base / "cold_users.parquet").set_index("user_idx")
    hist = pd.read_parquet(base / "cold_user_history.parquet")
    ex = pd.read_parquet(base / "exclude_cold_user.parquet").set_index("user_idx")["items"]
    tg = pd.read_parquet(base / "target_cold_user.parquet")
    n1 = len(ix.T); pg = _pop_group(d, n1)
    tg = tg.assign(target_pop_group=pg[tg.item_idx.to_numpy()])
    users = np.sort(tg.user_idx.unique())
    hist = hist[hist.user_idx.isin(users)].set_index(["user_idx", "n_obs"])
    rows = []
    for name in names or list(sc):
        for n_obs in (0, 1, 3, 5):
            its = []
            for u in users:
                row = cu.loc[u]
                prefs = {"genres": list(row.declared_genres), "directors": list(row.declared_directors)}
                h = hist.loc[(u, n_obs)]
                its.append(sc[name](prefs, h.history_items, h.history_ratings, ex.loc[u], max(ks)))
            S, _ = metrics_from_arrays(users, np.stack(its), tg, ix.catalog, pg, ks)
            rows.append(_summ(S, {"model": name, "n_obs": n_obs}))
    return pd.DataFrame(rows)

