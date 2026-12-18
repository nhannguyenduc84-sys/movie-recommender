"""Data quality + anti-leakage gates G2-G10 (plan 2.1.8). Independent recomputation, not re-using pipeline code."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
DSS = [d for d in ["ml-1m", "ml-100k"] if (ROOT / f"data/processed/{d}/splits/cold/test/manifest.json").exists()]
pytestmark = pytest.mark.skipif(not DSS, reason="processed data not built")
STAGES = ["meta", "val", "test"]


def P(ds):
    return ROOT / "data/processed" / ds


def rd(ds, *parts):
    return pd.read_parquet(P(ds).joinpath(*parts))


@pytest.fixture(params=DSS, scope="module")
def ds(request):
    return request.param


@pytest.fixture(scope="module")
def inter_cache():
    return {}


def inter(ds, c):
    if ds not in c:
        c[ds] = rd(ds, "interactions.parquet")
    return c[ds]


def test_g2_g3_ids(ds, inter_cache):
    t = inter(ds, inter_cache)
    items, users = rd(ds, "items.parquet"), rd(ds, "users.parquet")
    assert not t.duplicated(["user_idx", "item_idx"]).any()
    assert (items.item_idx.to_numpy() == np.arange(1, len(items) + 1)).all()
    assert (users.user_idx.to_numpy() == np.arange(len(users))).all()
    assert t.item_idx.between(1, len(items)).all() and t.user_idx.between(0, len(users) - 1).all()
    assert t.rating.between(1, 5).all()
    # label/weight semantics (plan 2.1.5)
    assert set(t[t.rating == 3].label.unique()) == {"neutral"} and (t[t.rating == 3].w == 0).all()
    assert (t[t.rating == 5].w == 1.0).all() and np.allclose(t[t.rating == 4].w, 0.6)
    assert set(t[t.rating <= 2].label.unique()) == {"neg"}
    # seq_pos strictly 0..n-1 in (ts, movie) order
    g = t.groupby("user_idx")
    assert (g.seq_pos.max() + 1 == g.size()).all()
    assert (t.groupby("user_idx").ts.apply(lambda s: s.is_monotonic_increasing)).all()


def test_min_positive_filter(ds, inter_cache):
    t = inter(ds, inter_cache)
    assert (t[t.label == "pos"].groupby("user_idx").size() >= 5).all()


def test_gts_g4_g5_g6(ds, inter_cache):
    meta = json.loads((P(ds) / "splits/gts/split_meta.json").read_text())
    cut = [meta["cutoffs"][k] for k in ["T1", "T2", "T3"]]
    assert cut == sorted(cut)
    items = rd(ds, "items.parquet")
    catalog = set(items[items.in_eval_catalog].item_idx)
    prev = None
    for st, lo, hi in zip(STAGES, cut, cut[1:] + [1 << 62]):
        fit = rd(ds, "splits/gts", st, "fit.parquet")
        tg = rd(ds, "splits/gts", st, "target.parquet")
        assert fit.ts.max() < lo                                   # G4 (fit strictly before window)
        assert tg.ts.min() >= lo and tg.ts.max() < hi
        assert (tg.rating >= 4).all()
        assert not set(zip(tg.user_idx, tg.item_idx)) & set(zip(fit.user_idx, fit.item_idx))   # G5
        assert set(tg.item_idx) <= catalog                          # G6
        key = set(zip(fit.user_idx, fit.item_idx))
        if prev is not None:
            assert prev <= key                                      # fits are nested over stages
        prev = key
        assert tg.groupby("user_idx").is_first_in_window.sum().eq(1).all()
        # seq_eval never sees the future
        se = rd(ds, "splits/gts", st, "seq_eval.parquet")
        assert se.last_ts.max() < lo


def test_loo_g4_g5(ds, inter_cache):
    t = inter(ds, inter_cache)
    pos = t[t.label == "pos"]
    for st, k in zip(STAGES, [3, 2, 1]):
        fit = rd(ds, "splits/loo", st, "fit.parquet")
        tg = rd(ds, "splits/loo", st, "target.parquet")
        exp = pos[pos.pos_rank_from_end == k].set_index("user_idx")
        assert len(tg) == len(exp) and (tg.set_index("user_idx").item_idx == exp.item_idx.reindex(tg.user_idx).values).all()
        seq = tg.merge(t[["user_idx", "item_idx", "seq_pos"]], on=["user_idx", "item_idx"]).set_index("user_idx").seq_pos
        assert (fit.seq_pos < fit.user_idx.map(seq)).all()          # G4 per user
        assert fit.groupby("user_idx").seq_pos.max().lt(seq.reindex(fit.groupby("user_idx").seq_pos.max().index)).all()
        assert not set(zip(tg.user_idx, tg.item_idx)) & set(zip(fit.user_idx, fit.item_idx))   # G5
        ex = rd(ds, "splits/loo", st, "exclude.parquet").set_index("user_idx")["items"]
        assert all(set(fit[fit.user_idx == u].item_idx) <= set(ex[u]) for u in tg.user_idx.iloc[:50])


@pytest.mark.parametrize("proto,stage", [("gts", "meta"), ("gts", "test"), ("loo", "val"), ("cold", "test")])
def test_g7_item_stats_recomputed_from_fit(ds, proto, stage):
    fit = pd.read_parquet(P(ds) / "splits" / proto / stage / "fit.parquet")
    st = pd.read_parquet(P(ds) / "splits" / proto / stage / "item_stats.parquet").set_index("item_idx")
    pop = fit.groupby("item_idx").size().reindex(st.index, fill_value=0)
    assert (st["pop"] == pop).all()
    assert (st.pop_pos == fit[fit.label == "pos"].groupby("item_idx").size().reindex(st.index, fill_value=0)).all()
    assert ((st.pop_group == "cold") == (pop == 0)).all()
    # head/tail = smallest prefix/suffix reaching 20% of interactions (may overshoot by one item)
    tot = pop.sum()
    for g in ("head", "tail"):
        v = pop[st.pop_group == g]
        assert 0.2 <= v.sum() / tot <= 0.2 + v.max() / tot + 1e-9
        edge = v.min() if g == "head" else v.max()      # item adjacent to the mid group
        assert (v.sum() - edge) / tot < 0.2             # minimality
    # graph only has positives of fit
    ge = pd.read_parquet(P(ds) / "splits" / proto / stage / "graph_edges.parquet")
    assert len(ge) == (fit.label == "pos").sum() and set(ge.w.unique()) <= {1.0, np.float32(0.6)}
    assert not any(c.startswith("display_") for c in st.columns)    # CLAUDE.md rule 3


def test_g9_embeddings(ds):
    items = rd(ds, "items.parquet")
    T = np.load(P(ds) / "embeddings/item_content_bge-m3.npy")
    assert T.shape == (len(items) + 1, 1024) and not T[0].any()
    assert np.allclose(np.linalg.norm(T[1:], axis=1), 1, atol=1e-3)
    txt = rd(ds, "item_text.parquet")
    assert len(txt) == len(items)
    allowed = {"title", "genres", "director", "cast", "country", "keywords", "overview", "tagline"}
    assert set(txt.text_fields.explode().dropna()) <= allowed      # only static content fields (CLAUDE.md rule 3)
    assert not txt.text.str.contains(r"vote_|vote average|display_", regex=True).any()


def test_g10_cold(ds, inter_cache):
    t = inter(ds, inter_cache)
    d = P(ds) / "splits/cold"
    fit = pd.read_parquet(d / "test/fit.parquet")
    ci = set(pd.read_parquet(d / "cold_items.parquet").item_idx)
    cu = pd.read_parquet(d / "cold_users.parquet")
    assert not set(fit.item_idx) & ci and not set(fit.user_idx) & set(cu.user_idx)
    pos_n = t[t.label == "pos"].groupby("item_idx").size()
    assert all(pos_n.get(i, 0) >= 5 for i in ci)
    tci = pd.read_parquet(d / "target_cold_item.parquet")
    assert set(tci.item_idx) <= ci and not set(tci.user_idx) & set(cu.user_idx)
    # cold-user: target strictly after onboarding, onboarding items never targets, history inside onboarding window
    tcu = pd.read_parquet(d / "target_cold_user.parquet")
    hist = pd.read_parquet(d / "cold_user_history.parquet")
    cu = cu.set_index("user_idx")
    m = tcu.merge(t[["user_idx", "item_idx", "seq_pos", "label"]], on=["user_idx", "item_idx"])
    last_on = t.merge(cu.onboarding_items.explode().rename("item_idx").reset_index(), on=["user_idx", "item_idx"]) \
        .groupby("user_idx").seq_pos.max()
    assert len(m) == len(tcu) and (m.label == "pos").all()
    assert (m.seq_pos > m.user_idx.map(last_on)).all()
    assert all(not set(r.onboarding_items) & set(tcu[tcu.user_idx == u].item_idx) for u, r in cu.iloc[:100].iterrows())
    for r in hist[hist.n_obs > 0].head(200).itertuples():
        assert len(r.history_items) == r.n_obs
    assert (hist.n_obs.unique().tolist() == [0, 1, 3, 5])
    # val_warm: held-out last positive absent from fit
    vw = pd.read_parquet(d / "val_warm_target.parquet")
    assert not set(zip(vw.user_idx, vw.item_idx)) & set(zip(fit.user_idx, fit.item_idx))


def test_g8_tmdb_mapping(ds):
    mp = pd.read_parquet(ROOT / f"data/interim/{ds}/tmdb_mapping.parquet")
    frac = (mp.map_confidence >= 0.85).mean()
    assert frac >= (0.98 if ds == "ml-1m" else 0.95), frac


def test_seq_files(ds):
    for proto, st in [("gts", "val"), ("loo", "test"), ("cold", "test")]:
        d = P(ds) / "splits" / proto / st
        se = pd.read_parquet(d / "seq_eval.parquet")
        fit = pd.read_parquet(d / "fit.parquet")
        L = len(se.input_seq.iloc[0])
        for r in se.head(30).itertuples():
            s = np.asarray(r.input_seq)
            assert (s[: L - r.input_len] == 0).all() and (s[L - r.input_len:] > 0).all()   # left padding
            user_items = set(fit[fit.user_idx == r.user_idx].item_idx)
            assert set(s[s > 0]) <= user_items
        stn = pd.read_parquet(d / "seq_train.parquet")
        assert (stn.seq_len >= 2).all() and (stn.item_seq.map(len) == stn.seq_len).all()


@pytest.mark.parametrize("ds", DSS)
def test_same_second_order_is_not_item_id_order(ds):
    """D-014: within one (user, second) the order must not follow item_idx (would leak a fake sequential signal)."""
    from recsys.utils.io import processed
    r = pd.read_parquet(processed(ds) / "interactions.parquet", columns=["user_idx", "item_idx", "ts", "seq_pos"])
    r = r.sort_values(["user_idx", "seq_pos"])
    same = (r.user_idx.values[1:] == r.user_idx.values[:-1]) & (r.ts.values[1:] == r.ts.values[:-1])
    inc = (r.item_idx.values[1:] > r.item_idx.values[:-1])[same]
    assert same.sum() > 1000 and 0.45 < inc.mean() < 0.55
