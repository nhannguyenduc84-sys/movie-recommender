"""Task 3.5 – Branch 3: constraint filter + ordered relaxation, Rocchio profile, popularity prior, `recommend_cold`.

    q       = alpha*q0 + beta*t_plus - gamma*t_minus        (t_plus/t_minus = w-weighted mean of positive / negative items)
    score_i = cos(q, t_i) + lam_pop * log_pop_i / max(log_pop)
    q0      = normalised mean of entity centroids (genre / director / actor) = mean t_i of the catalog items that carry
              the entity (no interactions -> no leakage, plan R12)

Item vectors, entity centroids and metadata are static / global by design.  Popularity comes from the stage's fit
(`item_stats.log_pop`) in experiments, or from `n_ratings_total` for the product API (`recommend_cold`).

Constraint filter `filters = {genres, directors, actors, countries, year}`; items are *ranked by the first relaxation
level at which they pass, then by score*, so the list always contains K items and strict matches always come first.
Levels (plan Phụ lục A): 0 all constraints | 1 drop country | 2 year +-5 | 3 year +-10 | 4 drop year |
5 genre AND -> OR | 6 drop director/actor | 7 drop genre."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from recsys.models.base import Recommender
from recsys.utils.io import processed

N_LEVELS = 8


class ContentIndex:
    """Static catalog view shared by the warm-user branch, the cold-user evaluation and the product API."""

    def __init__(self, ds_dir: Path, log_pop: np.ndarray | None = None):
        ds_dir = Path(ds_dir)
        self.T = np.load(ds_dir / "embeddings/item_content_bge-m3.npy").astype("float32")
        self.items = pd.read_parquet(ds_dir / "items.parquet")
        n1 = len(self.T)
        self.catalog = np.zeros(n1, bool); self.catalog[self.items.item_idx[self.items.in_eval_catalog]] = True
        ei = pd.read_parquet(ds_dir / "embeddings/entity_index.parquet")
        self.C = np.load(ds_dir / "embeddings/entity_centroids_bge-m3.npy").astype("float32")
        self.ent_row = dict(zip(ei.entity_key, ei.entity_row))
        self.ent_name = {(t, n.lower()): k for k, t, n in zip(ei.entity_key, ei.entity_type, ei.display_name)}
        it = self.items.set_index("item_idx").reindex(range(n1))
        self.year = it.year.fillna(0).to_numpy("int64")
        def seq(v):                       # padding row / missing metadata -> NaN or None
            return [] if v is None or isinstance(v, float) else list(v)
        self.genres = [set(seq(g)) for g in it.genres]
        self.dir_keys = [{f"director:{x}" for x in seq(v)} for v in it.director_ids]
        self.act_keys = [{f"actor:{x}" for x in seq(v)} for v in it.cast_ids]
        self.countries = [set(seq(c)) for c in it.countries]
        if log_pop is None:
            log_pop = np.log1p(it.n_ratings_total.fillna(0).to_numpy("float64"))
        self.set_pop(log_pop)

    def set_pop(self, log_pop):
        lp = np.asarray(log_pop, "float32")
        self.pop = lp / max(float(lp[self.catalog].max()), 1e-9)

    # ---- profile -------------------------------------------------------------------------------------
    def entity_keys(self, prefs: dict) -> list[str]:
        ks = []
        for g in prefs.get("genres") or []:
            ks.append(g if g.startswith("genre:") else f"genre:{g}")
        for typ, field in (("director", "directors"), ("actor", "actors")):
            for v in prefs.get(field) or []:
                ks.append(v if ":" in str(v) else self.ent_name.get((typ, str(v).lower()), ""))
        return [k for k in ks if k in self.ent_row]

    def q0(self, prefs: dict | None):
        ks = self.entity_keys(prefs or {})
        if not ks:
            return None
        v = self.C[[self.ent_row[k] for k in ks]].mean(0)
        return v / max(np.linalg.norm(v), 1e-9)

    def query(self, q0, pos_items, pos_w, neg_items, alpha=1.0, beta=0.75, gamma=0.15):
        q = np.zeros(self.T.shape[1], "float32")
        if q0 is not None:
            q += alpha * q0
        if len(pos_items):
            w = np.asarray(pos_w, "float32"); q += beta * (w @ self.T[pos_items]) / w.sum()
        if len(neg_items):
            q -= gamma * self.T[neg_items].mean(0)
        return q

    def score(self, q, lam_pop=0.05):
        n = np.linalg.norm(q)
        s = (self.T @ q) / n if n > 1e-9 else np.zeros(len(self.T), "float32")
        return s + lam_pop * self.pop

    # ---- filter + relaxation -------------------------------------------------------------------------
    def levels(self, filters: dict | None) -> np.ndarray:
        """int8 (N+1,) first relaxation level at which each item passes (0 = strict match)."""
        f = filters or {}
        n1 = len(self.T)
        G = set(f.get("genres") or []); D = {d if ":" in str(d) else self.ent_name.get(("director", str(d).lower()), "")
                                             for d in f.get("directors") or []} - {""}
        A = {a if ":" in str(a) else self.ent_name.get(("actor", str(a).lower()), "") for a in f.get("actors") or []} - {""}
        Co = set(f.get("countries") or []); yr = f.get("year")
        if not (G or D or A or Co or yr):
            return np.zeros(n1, "int8")
        yv = self.year
        g_and = np.array([G <= s for s in self.genres]) if G else np.ones(n1, bool)
        g_or = np.array([bool(G & s) for s in self.genres]) if G else np.ones(n1, bool)
        d_ok = np.array([bool(D & s) for s in self.dir_keys]) if D else np.ones(n1, bool)
        a_ok = np.array([bool(A & s) for s in self.act_keys]) if A else np.ones(n1, bool)
        c_ok = np.array([bool(Co & s) for s in self.countries]) if Co else np.ones(n1, bool)

        def y_ok(m):
            return ((yv >= yr[0] - m) & (yv <= yr[1] + m)) if yr else np.ones(n1, bool)
        pas = [g_and & d_ok & a_ok & c_ok & y_ok(0), g_and & d_ok & a_ok & y_ok(0), g_and & d_ok & a_ok & y_ok(5),
               g_and & d_ok & a_ok & y_ok(10), g_and & d_ok & a_ok, g_or & d_ok & a_ok, g_or, np.ones(n1, bool)]
        lvl = np.full(n1, N_LEVELS - 1, "int8")
        for L in range(N_LEVELS - 1, -1, -1):
            lvl[pas[L]] = L
        return lvl

    def rank(self, score, exclude=None, filters=None, k=20, use_filter=True):
        """-> (items, levels) top-k catalog items, strict matches first, never fewer than k (if catalog allows)."""
        s = score.astype("float64").copy()
        ok = self.catalog.copy(); ok[0] = False
        if exclude is not None and len(exclude):
            ok[np.asarray(exclude, "int64")] = False
        lvl = self.levels(filters) if use_filter else np.zeros(len(s), "int8")
        idx = np.flatnonzero(ok)
        o = np.lexsort((idx, -s[idx], lvl[idx]))[:k]
        return idx[o], lvl[idx[o]]


class ContentRocchio(Recommender):
    """Branch 3 for warm users of a stage: profile from the user's fit positives (weighted) and negatives."""
    name = "content_rocchio"
    DEFAULTS = {"alpha": 1.0, "beta": 0.75, "gamma": 0.15, "lam_pop": 0.05}

    def _fit(self):
        D = self.data
        self.index = ContentIndex(D.ds_dir)
        self.index.set_pop(D.item_stats.set_index("item_idx").log_pop.reindex(range(D.n_items + 1), fill_value=0).to_numpy())
        ng = D.fit[D.fit.label == "neg"]
        from scipy import sparse
        self.Xn = sparse.csr_matrix((np.ones(len(ng), "float32"), (ng.user_idx, ng.item_idx)), shape=D.X.shape)

    def _score(self, u):
        c, T = self.cfg, self.index.T
        Xw = self.data.X_w[u]
        wsum = np.asarray(Xw.sum(1)).ravel()
        P = np.asarray(Xw @ T) / np.maximum(wsum, 1e-9)[:, None]
        Xn = self.Xn[u]; nn = np.asarray(Xn.sum(1)).ravel()
        N = np.asarray(Xn @ T) / np.maximum(nn, 1)[:, None]
        Q = c["beta"] * P - c["gamma"] * N
        nq = np.linalg.norm(Q, axis=1, keepdims=True)
        S = (Q @ T.T) / np.maximum(nq, 1e-9)
        return S + c["lam_pop"] * self.index.pop[None]

    def _set_state(self, st):
        self._fit()


# Product default for the popularity prior.  The plan's 0.05 gives NDCG@20 ~ 0.03 on cold users (results/cold_user_ml-1m.csv,
# plan_default) vs 0.124-0.128 for the meta-tuned 0.8 (MostPop 0.149); 0.8 was chosen on warm-user meta (D-017), not on cold targets.
PRODUCT_LAM_POP = 0.8


def recommend_cold(prefs: dict, filters: dict, history: list[tuple[int, int]], k: int = 20, *, index: ContentIndex | None = None,
                   ds: str = "ml-1m", alpha=1.0, beta=0.75, gamma=0.15, lam_pop=PRODUCT_LAM_POP, relax=True) -> list[dict]:
    """Product API (KB1/KB4). prefs={genres,directors,actors}; filters={genres,directors,actors,countries,year:(lo,hi)};
    history=[(item_idx, rating)]. Always returns k items (fewer only if the catalog is smaller).
    `lam_pop` defaults to PRODUCT_LAM_POP (0.8), not the plan's 0.05 (see comment above)."""
    ix = index or ContentIndex(processed(ds))
    hist = [(int(i), int(r)) for i, r in history]
    pos = [i for i, r in hist if r >= 4]; w = [1.0 if r == 5 else 0.6 for i, r in hist if r >= 4]
    neg = [i for i, r in hist if r <= 2]
    q = ix.query(ix.q0(prefs), pos, w, neg, alpha, beta, gamma)
    s = ix.score(q, lam_pop)
    items, lv = ix.rank(s, [i for i, _ in hist], filters, k, use_filter=relax)
    meta = ix.items.set_index("item_idx")
    return [{"item_idx": int(i), "title": meta.title[i], "score": float(s[i]), "relax_level": int(l),
             "year": int(meta.year[i]), "genres": list(meta.genres[i])} for i, l in zip(items, lv)]


def genre_pop(index: ContentIndex, genres: list[str], k: int = 20, exclude=None, pop=None):
    """Baseline for n_obs=0 ("MostPop-theo-genre"): the most popular items that share >= 1 declared genre; if fewer than
    k such items exist the list is completed with the globally most popular ones."""
    G = set(genres)
    m = np.array([bool(G & s) for s in index.genres], "float64")
    base = index.pop if pop is None else pop
    return index.rank(m * 2.0 + base / max(float(base.max()), 1e-9), exclude, None, k, use_filter=False)[0]
