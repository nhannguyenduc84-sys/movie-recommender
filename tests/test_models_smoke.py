"""Tasks 2.1–2.5 smoke tests on ml-100k LOO meta (skipped when processed data is absent)."""
import numpy as np
import pandas as pd
import pytest

from recsys.eval.evaluator import evaluate
from recsys.eval.export import export_topk, topk_arrays
from recsys.models.content_knn import BGEKNN
from recsys.models.heuristic import MostPop, Random, RecentPop
from recsys.models.knn import EASE, ItemKNN
from recsys.utils.io import ROOT

D = ROOT / "data/processed/ml-100k/splits/loo/meta"
pytestmark = pytest.mark.skipif(not (D / "fit.parquet").exists(), reason="processed data not built")


@pytest.mark.parametrize("cls,cfg", [(MostPop, {}), (RecentPop, {}), (Random, {}), (ItemKNN, {"k": 20}), (EASE, {}), (BGEKNN, {})])
def test_contract_and_topk_invariants(cls, cfg, tmp_path):
    m = cls(**cfg).fit(D)
    users, items, scores = topk_arrays(m, D, 100)
    ex = pd.read_parquet(D / "exclude.parquet").set_index("user_idx")["items"]
    assert items.shape == (len(users), 100) and np.isfinite(scores).all()
    assert (np.diff(scores, axis=1) <= 0).all()                           # descending
    assert all(len(set(r)) == 100 for r in items[:50])                    # no duplicates
    assert m.data.catalog[items].all()                                    # only eval-catalog items
    for u, r in list(zip(users, items))[:50]:
        assert not set(r) & set(ex[u])                                    # exclude respected (rule 4)
    S = m.score_all(users[:3])
    assert S.shape == (3, m.data.n_items + 1) and np.isneginf(S[:, 0]).all()
    uu = np.array([users[0], users[1]]); ii = np.array([5, 7])
    assert np.allclose(m.score(uu, ii), [S_[i] for S_, i in zip(m.score_all(uu), ii)])
    out = tmp_path / "t.parquet"; export_topk(m, D, out)
    s, _ = evaluate(out, D)
    assert 0 <= s["Recall@20"] <= 1 and s["n_users"] > 0


def test_ordering_sanity():
    res = {}
    for cls in (Random, MostPop, EASE):
        m = cls().fit(D); u, i, _ = topk_arrays(m, D, 20)
        from recsys.eval.evaluator import evaluate_arrays
        res[cls.name] = evaluate_arrays(u, i, D)[0]["NDCG@20"]
    assert res["random"] < res["mostpop"] < res["ease"]


def test_save_load_roundtrip(tmp_path):
    m = EASE(lam=300.0).fit(D); m.save(tmp_path)
    m2 = EASE.load(tmp_path)
    u = np.array([0, 1])
    assert np.allclose(m.score_all(u), m2.score_all(u))


def test_users_without_history_fall_back_to_popularity():
    m = MostPop().fit(D)
    nf = np.flatnonzero(m.data.n_fit == 0)
    if len(nf):
        e = EASE().fit(D)
        assert np.allclose(e.score_all(nf[:1])[0, 1:], m.score_all(nf[:1])[0, 1:])


def test_torch_models_and_loaders():
    pytest.importorskip("torch")
    from recsys.data.loaders import SeqEvalDataset, SeqTrainDataset, make_loader
    from recsys.models.mf_graph import BPRMF, LightGCN
    from recsys.models.sequential import GRU4Rec, SASRec
    ds = SeqTrainDataset(D, 50)
    b = next(iter(make_loader(ds, 8)))
    assert b["x"].shape == (8, 50) and b["y"].shape == b["mask"].shape == (8, 50)
    assert (b["mask"] <= (b["y"] > 0)).all()                              # loss only where a target exists
    assert len(SeqEvalDataset(D)) > 0
    for cls, cfg in [(BPRMF, {"epochs": 1}), (LightGCN, {"epochs": 1}), (GRU4Rec, {"epochs": 1, "max_len": 50}),
                     (SASRec, {"epochs": 1, "max_len": 50})]:
        m = cls(**cfg).fit(D)
        S = m.score_all(np.array([0, 1, 2]))
        assert S.shape[0] == 3 and np.isfinite(S[:, 1:]).all(), cls.name
