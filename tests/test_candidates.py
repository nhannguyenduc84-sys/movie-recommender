"""Task 4.1 – candidate union / full-rank / candidate recall (synthetic data, no pipeline files needed)."""
import numpy as np
import pandas as pd
import pytest

from recsys.fusion.candidates import candidate_recall, rank_matrix, union_rows

N1 = 30


def _scores(seed, B=4):
    s = np.random.default_rng(seed).normal(size=(B, N1)).astype("float32")
    s[:, 0] = -np.inf                                   # padding column
    s[1, 5:9] = -np.inf                                 # user 1: some items excluded
    return s


def test_rank_matrix_matches_bruteforce_and_ties_break_to_smaller_idx():
    s = _scores(0); s[2, 10:14] = 1.5                   # tie block
    r = rank_matrix(s)
    for b in range(len(s)):
        order = sorted(range(N1), key=lambda i: (-s[b, i], i))
        assert all(r[b, i] == pos + 1 for pos, i in enumerate(order))
    assert list(r[2, 10:14]) == sorted(r[2, 10:14])     # same score -> ascending item order


def test_union_rows_membership_flags_and_order():
    users = np.array([7, 3, 9, 4])
    sc = {"lgcn": _scores(1), "seq": _scores(2), "cont": _scores(3)}
    out = union_rows(users, sc, m=5)
    df = pd.DataFrame(out)
    assert (df.groupby("user_idx").item_idx.apply(lambda x: x.is_monotonic_increasing)).all()
    assert df.n_src.between(1, 3).all()
    for k, s in sc.items():                              # src flag == item is in this branch's top-5
        for b, u in enumerate(users):
            top = set(np.argsort(-s[b], kind="stable")[:5])
            got = set(df[(df.user_idx == u) & (df[f"src_{k}"] == 1)].item_idx)
            assert got == top
    # every union row carries the branch's exact score and full-rank, also where the branch did not select it
    r = rank_matrix(sc["seq"])
    row = df.iloc[0]
    b = list(users).index(row.user_idx)
    assert row.r_seq == r[b, int(row.item_idx)] and row.s_seq == pytest.approx(sc["seq"][b, int(row.item_idx)])
    # masked items (-inf) never enter the union; each user gets at most 3*m and at least m candidates
    assert not ((df.user_idx == 3) & df.item_idx.between(5, 8)).any()
    assert df.groupby("user_idx").size().between(5, 15).all()


def test_smaller_k_cand_is_a_filter_on_rank_full():
    users = np.arange(4)
    sc = {"lgcn": _scores(4), "seq": _scores(5), "cont": _scores(6)}
    big = pd.DataFrame(union_rows(users, sc, m=12))
    small = pd.DataFrame(union_rows(users, sc, m=4))
    sel = big[(big[["r_lgcn", "r_seq", "r_cont"]] <= 4).any(axis=1)]
    assert set(zip(sel.user_idx, sel.item_idx)) == set(zip(small.user_idx, small.item_idx))


def _cand_and_target():
    cand = pd.DataFrame({"user_idx": [0, 0, 0, 1, 1], "item_idx": [1, 2, 3, 1, 4],
                         "r_a": [1, 30, 50, 2, 90], "r_b": [5, 1, 70, 60, 3]})
    tg = pd.DataFrame({"user_idx": [0, 0, 1, 1, 2], "item_idx": [1, 3, 4, 9, 7], "gain": 1,
                       "user_type": pd.Categorical(["warm"] * 4 + ["sparse"]),
                       "target_pop_group": pd.Categorical(["head", "tail", "mid", "tail", "head"])})
    return cand, tg


def test_candidate_recall_values_and_branch_monotonic():
    cand, tg = _cand_and_target()
    r = candidate_recall(cand, tg, "val", ms=(10, 100), n_items1=20)
    u10 = r[(r.source == "union") & (r.M == 10)].iloc[0]
    # M=10: user0 hits item1 (r_a=1) -> 1/2 ; user1 hits item4 (r_b=3) -> 1/2 ; sparse user excluded
    assert u10.n_users == 2 and u10.recall == pytest.approx(0.5) and u10.hit_rate == pytest.approx(1.0)
    assert u10["recall_tail"] == pytest.approx(0.0) and u10["recall_head"] == pytest.approx(1.0)
    u100 = r[(r.source == "union") & (r.M == 100)].iloc[0]
    assert u100.recall == pytest.approx((1.0 + 0.5) / 2)                  # user0 both, user1 only item4 (item 9 absent)
    assert u100["oracle_Recall@20"] == pytest.approx(u100.recall)
    for src in ("a", "b"):                                                 # union >= any single branch, larger M >= smaller M
        for m in (10, 100):
            assert u100.recall >= r[(r.source == src) & (r.M == m)].iloc[0].recall - 1e-9
        assert r[(r.source == src) & (r.M == 100)].iloc[0].recall >= r[(r.source == src) & (r.M == 10)].iloc[0].recall


def test_candidate_recall_refuses_test_stage():
    cand, tg = _cand_and_target()
    with pytest.raises(ValueError, match="test"):
        candidate_recall(cand, tg, "test")
