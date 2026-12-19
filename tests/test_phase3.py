"""Phase 3 tests (3.1, 3.3, 3.4, 3.5). Augment tests are pure numpy; model tests use ml-100k LOO meta and are skipped
when the processed data (or torch) is absent."""
import numpy as np
import pandas as pd
import pytest

from recsys.augment.coserec import OPS, augment, crop, insert, mask, reorder, substitute
from recsys.utils.io import ROOT

NBR = np.zeros((50, 5), "int64"); NBR[1:] = (np.arange(1, 50)[:, None] + np.arange(1, 6)[None]) % 49 + 1


def _seq(n):
    return np.arange(1, n + 1), (np.arange(n) % 5 + 1).astype("int8")


def test_crop_length_and_contiguity():
    rng = np.random.default_rng(0); it, rt = _seq(30)
    for _ in range(20):
        a, b = crop(it, rt, rng, 0.6)
        assert len(a) == 18 and (np.diff(a) == 1).all() and len(a) == len(b)
    a, b = crop(*_seq(9), rng, 0.6)                       # short sequence: never cropped
    assert len(a) == 9


def test_mask_fraction_and_rating_zeroed():
    it, rt = _seq(20); a, b = mask(it, rt, np.random.default_rng(1), 0.3)
    assert (a == 0).sum() == 6 and ((a == 0) == (b == 0)).all() and len(a) == 20
    assert (a[a > 0] == it[a > 0]).all()


def test_reorder_is_permutation_of_one_window():
    it, rt = _seq(30); a, b = reorder(it, rt, np.random.default_rng(2), 0.2)
    assert sorted(a) == list(it) and len(a) == 30 and (a != it).sum() <= 6
    assert (b == rt[a - 1]).all()                       # ratings travel with their items


def test_substitute_and_insert():
    it, rt = _seq(20); rng = np.random.default_rng(3)
    a, b = substitute(it, rt, rng, NBR, 0.3)
    assert len(a) == 20 and 1 <= (a != it).sum() <= 6 and (b == rt).all()
    c, d = insert(it, rt, rng, NBR, 0.3)
    assert len(c) == 26 == len(d)
    c2, _ = insert(it, rt, rng, NBR, 0.3, max_len=22)
    assert len(c2) == 22


def test_augment_dispatch_all_ops_and_short_seq():
    rng = np.random.default_rng(4)
    for op in OPS:
        a, b = augment(*_seq(15), rng, NBR, (op,))
        assert len(a) == len(b) >= 1
    a, b = augment(*_seq(5), rng, NBR, ("crop",))          # crop impossible -> falls back, still valid
    assert len(a) == len(b) >= 1


D = ROOT / "data/processed/ml-100k/splits/loo/meta"
needs_data = pytest.mark.skipif(not (D / "fit.parquet").exists(), reason="processed data not built")


@needs_data
def test_neighbor_tables():
    from recsys.augment.coserec import neighbor_table
    for src in ("mixed", "cooc", "content"):
        t = neighbor_table(D, src, 10)
        assert t.shape[1] == 10 and (t[0] == 0).all() and (t >= 0).all()
        assert not (t[1:] == np.arange(len(t))[1:, None]).any()   # never its own neighbour


@needs_data
def test_rocchio_relaxation_always_returns_k_and_strict_first():
    from recsys.models.content_rocchio import ContentIndex, recommend_cold
    ix = ContentIndex(D.parents[2])
    for f in ({}, {"genres": ["Western", "Sci-Fi", "Musical"], "year": (1990, 1991), "countries": ["XX"]},
              {"directors": ["Nobody Atall"]}):
        out = recommend_cold({"genres": ["Drama"]}, f, [], 20, index=ix)
        assert len(out) == 20 and len({o["item_idx"] for o in out}) == 20
        lv = [o["relax_level"] for o in out]
        assert lv == sorted(lv)                                   # strict matches always come first
    out = recommend_cold({"genres": ["Comedy"]}, {"genres": ["Comedy"]}, [(1, 5)], 20, index=ix)
    assert all(o["item_idx"] != 1 for o in out)                   # history is excluded
    assert all("Comedy" in o["genres"] for o in out if o["relax_level"] == 0)


@needs_data
def test_recommend_cold_default_is_popularity_aware():
    """The plan's lam_pop=0.05 makes KB1 near-random (D-018); the product default must stay popularity-aware."""
    import inspect

    from recsys.models.content_rocchio import PRODUCT_LAM_POP, ContentIndex, recommend_cold
    assert inspect.signature(recommend_cold).parameters["lam_pop"].default == PRODUCT_LAM_POP >= 0.5
    ix = ContentIndex(D.parents[2])
    out = recommend_cold({"genres": ["Comedy"]}, {}, [], 20, index=ix)
    pop = ix.pop
    assert np.mean([pop[o["item_idx"]] for o in out]) > np.mean(pop[ix.catalog])   # more popular than the catalog average


@needs_data
def test_rocchio_branch_contract_and_beats_random():
    from recsys.eval.evaluator import evaluate_arrays
    from recsys.eval.export import topk_arrays
    from recsys.models.content_rocchio import ContentRocchio
    from recsys.models.heuristic import Random
    r = {}
    for cls in (Random, ContentRocchio):
        m = cls().fit(D); u, i, s = topk_arrays(m, D, 20)
        assert np.isfinite(s).all()
        r[cls.name] = evaluate_arrays(u, i, D)[0]["NDCG@20"]
    assert r["content_rocchio"] > r["random"]


@needs_data
def test_ca_lightgcn_and_sasrec_cl_smoke():
    pytest.importorskip("torch")
    from recsys.eval.export import topk_arrays
    from recsys.models.lightgcn_ca import CALightGCN
    from recsys.models.sasrec_cl import SASRecCL
    for m in (CALightGCN(epochs=2, batch=2048), SASRecCL(epochs=2, batch=128)):
        m.fit(D)
        u, i, s = topk_arrays(m, D, 20, users=None)
        assert np.isfinite(s).all() and m.data.catalog[i].all()
        ex = pd.read_parquet(D / "exclude.parquet").set_index("user_idx")["items"]
        assert not set(i[0]) & set(ex[u[0]])


@needs_data
def test_ca_lightgcn_cold_item_has_no_id_part():
    torch = pytest.importorskip("torch")
    from recsys.models.lightgcn_ca import CALightGCN
    m = CALightGCN(epochs=1, batch=2048).fit(D)
    deg0 = np.flatnonzero(np.asarray(m.net.isolated.cpu()).ravel() > 0)
    deg0 = deg0[deg0 > 0]
    if len(deg0):
        with torch.no_grad():
            e0, _ = m.net.item0(0.0)
            id_part = m.net.I.weight * m.net.has_id
        assert float(id_part[deg0].abs().max()) == 0.0 and float(e0[deg0].abs().sum()) > 0
