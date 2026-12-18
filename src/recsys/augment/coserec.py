"""Task 3.3 – CoSeRec-lite sequence augmentation (crop / mask / reorder / substitute / insert).

Every operator works on parallel arrays `(items, ratings)` of ONE user's (unpadded, time-ordered) sequence and
returns a new pair of the same dtype.  Substitute/Insert use an item-neighbour table `nbr (N+1, k)` built only from
the stage's fit (co-occurrence) and/or static content (BGE cosine), see `neighbor_table`.

Conventions (plan Phụ lục A): crop eta=0.6, mask gamma=0.3, reorder beta=0.2, substitute/insert ratio 0.3;
sequences shorter than `min_crop_len` (10) are never cropped.  A masked position becomes item 0 / rating 0, which the
encoder treats as padding (keeps positions, hides the content).  An inserted item inherits the rating of the item it
is inserted after (the user never rated it; this keeps the rating embedding in-distribution)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import sparse

OPS = ("crop", "mask", "reorder", "substitute", "insert")


def crop(items, ratings, rng, eta=0.6, min_crop_len=10):
    n = len(items)
    if n < min_crop_len:
        return items.copy(), ratings.copy()
    m = max(1, int(eta * n)); s = int(rng.integers(0, n - m + 1))
    return items[s:s + m].copy(), ratings[s:s + m].copy()


def mask(items, ratings, rng, gamma=0.3):
    n = len(items); k = int(gamma * n)
    it, rt = items.copy(), ratings.copy()
    if k:
        ix = rng.choice(n, k, replace=False)
        it[ix] = 0; rt[ix] = 0
    return it, rt


def reorder(items, ratings, rng, beta=0.2):
    n = len(items); m = int(beta * n)
    it, rt = items.copy(), ratings.copy()
    if m >= 2:
        s = int(rng.integers(0, n - m + 1)); p = rng.permutation(m)
        it[s:s + m] = items[s:s + m][p]; rt[s:s + m] = ratings[s:s + m][p]
    return it, rt


def substitute(items, ratings, rng, nbr, ratio=0.3):
    n = len(items); k = int(ratio * n)
    it, rt = items.copy(), ratings.copy()
    if k:
        ix = rng.choice(n, k, replace=False)
        cand = nbr[items[ix]]                                   # (k, K)
        pick = cand[np.arange(k), rng.integers(0, cand.shape[1], k)]
        ok = pick > 0
        it[ix[ok]] = pick[ok]
    return it, rt


def insert(items, ratings, rng, nbr, ratio=0.3, max_len=None):
    n = len(items); k = int(ratio * n)
    if not k:
        return items.copy(), ratings.copy()
    ix = np.sort(rng.choice(n, k, replace=False))
    cand = nbr[items[ix]]
    pick = cand[np.arange(k), rng.integers(0, cand.shape[1], k)]
    ok = pick > 0
    it = np.insert(items, ix[ok] + 1, pick[ok])
    rt = np.insert(ratings, ix[ok] + 1, ratings[ix[ok]])
    if max_len:
        it, rt = it[-max_len:], rt[-max_len:]
    return it, rt


def augment(items, ratings, rng, nbr, ops=OPS, cfg=None, max_len=None):
    """Apply ONE operator chosen uniformly from `ops` (crop falls back to the remaining ones for short sequences)."""
    c = {"eta": 0.6, "gamma": 0.3, "beta": 0.2, "ratio": 0.3, "min_crop_len": 10, **(cfg or {})}
    pool = [o for o in ops if not (o == "crop" and len(items) < c["min_crop_len"])] or ["mask"]
    op = pool[int(rng.integers(len(pool)))]
    if op == "crop":
        return crop(items, ratings, rng, c["eta"], c["min_crop_len"])
    if op == "mask":
        return mask(items, ratings, rng, c["gamma"])
    if op == "reorder":
        return reorder(items, ratings, rng, c["beta"])
    if op == "substitute":
        return substitute(items, ratings, rng, nbr, c["ratio"])
    return insert(items, ratings, rng, nbr, c["ratio"], max_len)


def neighbor_table(split_dir: Path, source: str = "mixed", k: int = 20) -> np.ndarray:
    """(N+1, k) int neighbours. `mixed` = stage item_neighbors.npz (0.5 cos + 0.5 cooc, fit only);
    `cooc` = normalised co-occurrence only (fit only); `content` = BGE cosine only (static metadata, global)."""
    split_dir = Path(split_dir)
    z = np.load(split_dir / "item_neighbors.npz")
    if source == "mixed":
        return z["nbr_idx"][:, :k].astype("int64")
    n1 = z["nbr_idx"].shape[0]
    if source == "content":
        T = np.load(split_dir.parents[2] / "embeddings/item_content_bge-m3.npy").astype("float32")
        S = T @ T.T
    elif source == "cooc":
        C = sparse.csr_matrix((z["cooc_data"], z["cooc_indices"], z["cooc_indptr"]), shape=tuple(z["cooc_shape"]))
        S = C.toarray().astype("float32")
    else:
        raise ValueError(source)
    S[:, 0] = -np.inf; S[0, :] = -np.inf; np.fill_diagonal(S, -np.inf)
    idx = np.argpartition(-S, k, axis=1)[:, :k]
    val = np.take_along_axis(S, idx, 1)
    idx = np.take_along_axis(idx, np.argsort(-val, axis=1), 1).astype("int64")
    if source == "cooc":                                         # items without co-occurrence -> no neighbour (id 0)
        idx[np.take_along_axis(S, idx, 1) <= 0] = 0
    idx[0] = 0
    assert idx.shape == (n1, k)
    return idx
