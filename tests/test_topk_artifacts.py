"""Contract check of artifacts/topk/{model}/{protocol}_{stage}.parquet (plan 2.3.5) for every file that exists."""
import numpy as np
import pandas as pd
import pytest

from recsys.utils.io import ROOT

FILES = sorted((ROOT / "artifacts/topk").glob("*/*_*.parquet")) if (ROOT / "artifacts/topk").exists() else []
FILES = [f for f in FILES if f.stem.rsplit("_", 1)[-1] in ("meta", "val", "test")]


@pytest.mark.skipif(not FILES, reason="no exported topk artifacts")
@pytest.mark.parametrize("f", FILES, ids=lambda f: f"{f.parent.name}/{f.stem}")
def test_topk_contract(f):
    protocol, stage = f.stem.rsplit("_", 1)
    d = ROOT / "data/processed/ml-1m/splits" / protocol / stage
    if not (d / "exclude.parquet").exists():
        pytest.skip("processed data not built")
    tk = pd.read_parquet(f)
    items, scores = np.stack(tk["items"].to_numpy()), np.stack(tk["scores"].to_numpy())
    assert items.shape[1] == 100 and np.isfinite(scores).all() and (np.diff(scores, axis=1) <= 1e-6).all()
    assert tk.user_idx.is_unique and (items > 0).all()
    ex = pd.read_parquet(d / "exclude.parquet").set_index("user_idx")["items"]
    assert set(tk.user_idx) == set(ex.index)
    for u, r in list(zip(tk.user_idx, items))[:200]:
        assert len(set(r)) == 100 and not set(r) & set(ex[u])
