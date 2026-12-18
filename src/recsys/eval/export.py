"""Task 2.1 – export_topk: artifacts/topk/{model}/{protocol}_{stage}.parquet (plan 2.3.5)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

from recsys.models.base import Recommender


def rank_topk(scores: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Stable top-k: descending score, ties -> smaller item_idx first (deterministic)."""
    order = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    return order.astype("int32"), np.take_along_axis(scores, order, 1).astype("float32")


def topk_arrays(model: Recommender, split_dir: Path, k: int = 100, batch: int = 512, users=None):
    """-> (users, items [U,k], scores [U,k]) with `exclude` items and non-catalog items masked."""
    ex = pd.read_parquet(Path(split_dir) / "exclude.parquet")
    if users is not None:
        ex = ex[ex.user_idx.isin(users)]
    users = ex.user_idx.to_numpy("int32")
    cat = model.data.catalog
    items, scores = [], []
    for a in range(0, len(users), batch):
        u = users[a:a + batch]
        s = model.score_all(u)
        s[:, ~cat] = -np.inf
        for r, lst in enumerate(ex["items"].iloc[a:a + batch]):
            s[r, np.asarray(lst, dtype="int64")] = -np.inf
        i, v = rank_topk(s, k)
        items.append(i); scores.append(v)
    return users, np.concatenate(items), np.concatenate(scores)


def export_topk(model: Recommender, split_dir: Path, out: Path, k: int = 100) -> None:
    users, items, scores = topk_arrays(model, split_dir, k)
    assert np.isfinite(scores).all(), "fewer than k rankable items for some user"
    fl = lambda a: pa.FixedSizeListArray.from_arrays(pa.array(a.ravel()), k)
    out = Path(out); out.parent.mkdir(parents=True, exist_ok=True)
    pa.Table.from_pydict({"user_idx": pa.array(users), "items": fl(items), "scores": fl(scores)}).to_pandas().to_parquet(out, index=False)
