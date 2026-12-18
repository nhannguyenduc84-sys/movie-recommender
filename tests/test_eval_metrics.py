"""Task 2.1 – metric unit tests against hand-computed examples."""
import numpy as np
import pandas as pd
import pytest

from recsys.eval.evaluator import metrics_from_arrays
from recsys.eval.export import rank_topk

N1 = 120
CATALOG = np.ones(N1, bool); CATALOG[0] = False
PG = np.array(["cold", "head", "head", "head", "mid", "mid", "mid", "mid", "tail", "tail", "tail", "tail"] + ["mid"] * (N1 - 12), dtype=object)


def run(items, rows, ks=(10, 20)):
    tg = pd.DataFrame(rows, columns=["user_idx", "item_idx", "gain"])
    tg["target_pop_group"] = tg.item_idx.map(lambda i: PG[i])
    pad = np.array([list(r) + list(range(12, 12 + 100 - len(r))) for r in items])  # unique fillers, never targets
    return metrics_from_arrays(np.arange(len(items)), pad, tg, CATALOG, PG, ks)


def test_single_target_hand_example():
    # user0: target 5 at rank 3 ; user1: target 9 not in list (fillers never equal 9? make sure)
    items = [[1, 2, 5, 3, 4, 6, 7, 8, 10, 11], [1, 2, 3, 4, 5, 6, 7, 8, 10, 11]]
    s, pu = run(items, [(0, 5, 1), (1, 9, 1)], ks=(10,))
    assert pu["Recall@10"].tolist() == [1.0, 0.0]
    assert pu["NDCG@10"].iloc[0] == pytest.approx(1 / np.log2(4))
    assert pu["MRR@10"].tolist() == pytest.approx([1 / 3, 0.0])
    assert pu["Precision@10"].iloc[0] == pytest.approx(0.1)
    assert pu["MAP@10"].iloc[0] == pytest.approx(1 / 3)
    assert s["Recall@10"] == pytest.approx(0.5)


def test_multi_target_uses_min_k_denominator():
    # 3 targets {2,4,6}, K=2 list = [2, 7]: recall = 1/min(2,3) = 0.5; ideal DCG over 2 slots
    tg = [(0, 2, 1), (0, 4, 1), (0, 6, 1)]
    items = [[2, 7, 4, 6, 1, 3, 5, 8, 10, 11]]
    s, pu = run(items, tg, ks=(10,))
    # K=10: all 3 hit at ranks 1,3,4 -> recall = 3/min(10,3)=1
    assert pu["Recall@10"].iloc[0] == pytest.approx(1.0)
    dcg = 1 / np.log2(2) + 1 / np.log2(4) + 1 / np.log2(5)
    idcg = 1 + 1 / np.log2(3) + 1 / np.log2(4)
    assert pu["NDCG@10"].iloc[0] == pytest.approx(dcg / idcg)
    # MAP: precision at hit ranks 1,3,4 = 1, 2/3, 3/4 ; /min(10,3)
    assert pu["MAP@10"].iloc[0] == pytest.approx((1 + 2 / 3 + 3 / 4) / 3)


def test_graded_ndcg():
    # targets: item 2 (gain 2), item 3 (gain 1); list puts 3 first then 2
    s, pu = run([[3, 2, 1, 4, 5, 6, 7, 8, 10, 11]], [(0, 2, 2), (0, 3, 1)], ks=(10,))
    dcg = 1 / np.log2(2) + 2 / np.log2(3)
    idcg = 2 / np.log2(2) + 1 / np.log2(3)
    assert pu["NDCG@10_gain"].iloc[0] == pytest.approx(dcg / idcg)


def test_group_recall_and_diversity():
    # user0 targets head(1)+tail(9): list has only the head item; user1 target tail(10): hit
    items = [[1, 2, 3, 4, 5, 6, 7, 8, 11, 6 + 100], [10, 2, 3, 4, 5, 6, 7, 8, 11, 1]]
    items[0] = [1, 2, 3, 4, 5, 6, 7, 8, 11, 12]
    s, _ = run(items, [(0, 1, 1), (0, 9, 1), (1, 10, 1)], ks=(10, 20))
    assert s["Recall@20_head"] == pytest.approx(1.0)       # user0: 1/min(20,1)
    assert s["Recall@20_tail"] == pytest.approx(0.5)       # user0 miss, user1 hit
    assert s["n_users_tail"] == 2
    assert 0 < s["Coverage@10"] <= 1
    assert 0 <= s["Gini@10"] < 1


def test_gini_and_aplt():
    items = [[8, 9, 10, 11, 1, 2, 3, 4, 5, 6]] * 2
    s, _ = run(items, [(0, 8, 1), (1, 8, 1)], ks=(10,))
    assert s["APLT@10"] == pytest.approx(0.4)             # items 8..11 are tail: 4 of 10 slots
    assert s["Recall@10"] == pytest.approx(1.0)
    assert s["Gini@10"] > 0.9                              # identical lists -> exposure concentrated on 10 of 119 items


def test_rank_topk_is_stable_with_ties():
    sc = np.array([[0.0, 1.0, 1.0, 0.5, 1.0]], dtype="float32")
    i, v = rank_topk(sc, 4)
    assert i.tolist() == [[1, 2, 4, 3]] and v.tolist() == [[1.0, 1.0, 1.0, 0.5]]
