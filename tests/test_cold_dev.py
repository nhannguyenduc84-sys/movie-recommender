"""cold_dev = development twin of the cold protocol: never touches the real cold entities or anything after meta's cut."""
import pandas as pd
import pytest

from recsys.utils.io import ROOT

S = ROOT / "data/processed/ml-1m/splits"
pytestmark = pytest.mark.skipif(not (S / "cold_dev/test/fit.parquet").exists(), reason="cold_dev not built")


def test_cold_dev_disjoint_from_real_cold_and_past_only():
    ci = set(pd.read_parquet(S / "cold/cold_items.parquet").item_idx); cu = set(pd.read_parquet(S / "cold/cold_users.parquet").user_idx)
    di = set(pd.read_parquet(S / "cold_dev/cold_items.parquet").item_idx); du = set(pd.read_parquet(S / "cold_dev/cold_users.parquet").user_idx)
    assert not (ci & di) and not (cu & du) and di and du
    fit = pd.read_parquet(S / "cold_dev/test/fit.parquet")
    assert not fit.item_idx.isin(ci | di).any() and not fit.user_idx.isin(cu | du).any()    # G10 + disjointness
    t1 = pd.read_parquet(S / "gts/meta/fit.parquet").ts.max()
    assert fit.ts.max() <= t1                                                              # nothing after meta's fit
    for f in ("target_cold_item", "target_cold_user", "cold_user_history", "exclude_cold_user"):
        x = pd.read_parquet(S / f"cold_dev/{f}.parquet")
        assert not x.user_idx.isin(cu).any()
    tci = pd.read_parquet(S / "cold_dev/target_cold_item.parquet")
    assert tci.item_idx.isin(di).all() and not tci.user_idx.isin(du).any()
