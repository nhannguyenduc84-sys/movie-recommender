"""Task 4.1 – candidate union of the three frozen branches + candidate recall (plan 2.2.5, 2.3.5).

For one (protocol, stage) every branch is refit on that stage's `fit` only (frozen configs of D-021).  For each user the
candidate set is the union of the branches' top-M items (M = 100, the topk contract), after masking non-catalog items and
the user's `exclude` list.  For every union candidate we keep each branch's raw score and its *full-ranking* rank, so a
smaller K_cand per branch is just `rank_full <= K` (chosen on val; no rebuild).

Leakage rules (CLAUDE.md): building reads only `exclude.parquet` of the stage and the fitted models; the stage target is
read ONLY by `candidate_recall`, which refuses `stage == "test"` (the test target is touched once, by the final run).

Outputs
  artifacts/scores/{model}/{protocol}_{stage}_cand.parquet      user_idx, item_idx, score, rank_full
  artifacts/reranker/{protocol}/candidates_{stage}.parquet     user_idx, item_idx, src_{lgcn,seq,cont}, n_src
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from recsys.models.base import Recommender

BRANCHES = {"lightgcn_ca": "lgcn", "sasrec_cl": "seq", "content_rocchio": "cont"}   # model -> short name (plan 2.3.5)
M_MAX = 100


# ------------------------------------------------------------------------------ pure array logic ------------
def rank_matrix(scores: np.ndarray) -> np.ndarray:
    """(B, N1) scores -> (B, N1) int32 full-ranking rank, 1 = best; ties -> smaller item_idx first (same as `rank_topk`)."""
    order = np.argsort(-scores, axis=1, kind="stable")
    rank = np.empty(order.shape, dtype="int32")
    np.put_along_axis(rank, order, np.arange(1, scores.shape[1] + 1, dtype="int32")[None, :].repeat(len(scores), 0), 1)
    return rank


def union_rows(users: np.ndarray, scores: dict[str, np.ndarray], m: int = M_MAX) -> dict[str, np.ndarray]:
    """scores: short -> (B, N1) masked scores (-inf = not rankable).  -> column dict of the union candidates sorted by
    (user_idx, item_idx): user_idx, item_idx, and per branch `s_*`, `r_*` (full rank), `src_*` (in that branch's top-m)."""
    ranks = {k: rank_matrix(s) for k, s in scores.items()}
    src = {k: (ranks[k] <= m) & np.isfinite(scores[k]) for k in scores}
    in_union = np.zeros(next(iter(scores.values())).shape, bool)
    for v in src.values():
        in_union |= v
    rows, cols = np.nonzero(in_union)                               # row-major -> sorted by (user, item)
    out = {"user_idx": np.asarray(users)[rows].astype("int32"), "item_idx": cols.astype("int32")}
    for k in scores:
        out[f"s_{k}"] = scores[k][rows, cols].astype("float32")
        out[f"r_{k}"] = ranks[k][rows, cols]
        out[f"src_{k}"] = src[k][rows, cols].astype("int8")
    out["n_src"] = sum(out[f"src_{k}"] for k in scores).astype("int8")
    return out


# ------------------------------------------------------------------------------ building ---------------------
def masked_scores(model: Recommender, users: np.ndarray, exclude_lists) -> np.ndarray:
    """Same masking as `recsys.eval.export.topk_arrays`: non-catalog items and the user's `exclude` items -> -inf."""
    s = model.score_all(users)
    s[:, ~model.data.catalog] = -np.inf
    for r, lst in enumerate(exclude_lists):
        s[r, np.asarray(lst, dtype="int64")] = -np.inf
    return s


def build_stage(models: dict[str, Recommender], split_dir: Path, m: int = M_MAX, batch: int = 512) -> pd.DataFrame:
    """models: model name -> model fitted on `split_dir`.  Returns the long candidate table (all users with an
    `exclude` row, i.e. every user that has a target in this stage; no target is read)."""
    ex = pd.read_parquet(Path(split_dir) / "exclude.parquet")
    users = ex.user_idx.to_numpy("int32")
    parts = []
    for a in range(0, len(users), batch):
        u = users[a:a + batch]
        lists = ex["items"].iloc[a:a + batch]
        sc = {BRANCHES[n]: masked_scores(mod, u, lists) for n, mod in models.items()}
        parts.append(pd.DataFrame(union_rows(u, sc, m)))
    return pd.concat(parts, ignore_index=True)


def write_stage(cand: pd.DataFrame, root: Path, protocol: str, stage: str) -> None:
    root = Path(root)
    for name, short in BRANCHES.items():
        out = root / "scores" / name / f"{protocol}_{stage}_cand.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        cand[["user_idx", "item_idx"]].assign(score=cand[f"s_{short}"], rank_full=cand[f"r_{short}"]).to_parquet(out, index=False)
    out = root / "reranker" / protocol / f"candidates_{stage}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    cols = ["user_idx", "item_idx"] + [f"src_{s}" for s in BRANCHES.values()] + ["n_src"]
    cand[cols].to_parquet(out, index=False)


def agreement_with_topk(cand: pd.DataFrame, short: str, topk_path: Path, k: int = M_MAX) -> dict:
    """Does the refit reproduce the frozen `artifacts/topk` file?  Share of users whose top-k item set is identical, and
    mean overlap.  (The frozen file stays the contract; this only detects non-determinism / drift.)"""
    tk = pd.read_parquet(topk_path)
    items = np.stack(tk["items"].to_numpy())
    mine = cand[cand[f"r_{short}"] <= k]
    n1 = int(max(items.max(), cand.item_idx.max())) + 1
    key_tk = (np.repeat(tk.user_idx.to_numpy("int64"), items.shape[1]) * n1 + items.ravel())
    key_me = mine.user_idx.to_numpy("int64") * n1 + mine.item_idx.to_numpy("int64")
    inter = np.isin(key_me, key_tk)
    per_user = pd.Series(inter).groupby(mine.user_idx.to_numpy()).sum().reindex(tk.user_idx, fill_value=0)
    return {"users": len(tk), "identical_share": float((per_user.to_numpy() == items.shape[1]).mean()),
            "mean_overlap": float(per_user.mean() / items.shape[1])}


# ------------------------------------------------------------------------------ candidate recall ------------
def candidate_recall(cand: pd.DataFrame, target: pd.DataFrame, stage: str, ms=(20, 30, 50, 100), user_type: str = "warm",
                     n_items1: int | None = None, k_eval: int = 20) -> pd.DataFrame:
    """Recall of the target items inside the candidate set built from each branch's top-m (m in `ms`), for the union and
    for every single branch.  Metrics (mean over `user_type` users that have a target):
      n_cand · recall (|T∩C|/|T|) · hit_rate (>=1 target in C) · oracle_Recall@20 (upper bound of any reranker:
      min(|T∩C|, 20)/min(20,|T|)) · recall_{head,mid,tail} (users having a target in that group).
    The test target must never be used to tune anything -> refused for stage == 'test'."""
    if stage == "test":
        raise ValueError("candidate recall is computed on meta/val only; the test target is read once, at the final run")
    tg = target[target.user_type.astype(str) == user_type] if "user_type" in target else target
    n1 = n_items1 or int(max(cand.item_idx.max(), tg.item_idx.max())) + 1
    users = np.sort(tg.user_idx.unique())
    t_user = tg.user_idx.to_numpy("int64"); t_item = tg.item_idx.to_numpy("int64")
    t_grp = tg.target_pop_group.astype(str).to_numpy() if "target_pop_group" in tg else None
    n_t = pd.Series(1, index=t_user).groupby(level=0).sum().reindex(users).to_numpy()
    shorts = [c[2:] for c in cand.columns if c.startswith("r_")]
    cand_key = cand.user_idx.to_numpy("int64") * n1 + cand.item_idx.to_numpy("int64")
    rows = []
    for name, cols in [("union", shorts)] + [(s, [s]) for s in shorts]:
        for m in ms:
            sel = np.zeros(len(cand), bool)
            for s in cols:
                sel |= (cand[f"r_{s}"].to_numpy() <= m)
            ck = np.sort(cand_key[sel])
            hit = np.isin(t_user * n1 + t_item, ck)                         # per target row
            h = pd.Series(hit.astype(int), index=t_user).groupby(level=0).sum().reindex(users).to_numpy()
            r = {"stage": stage, "source": name, "M": m, "n_users": len(users),
                 "n_cand": float(sel.sum() / len(users)), "recall": float((h / n_t).mean()),
                 "hit_rate": float((h > 0).mean()), f"oracle_Recall@{k_eval}": float((np.minimum(h, k_eval) / np.minimum(k_eval, n_t)).mean())}
            if t_grp is not None:
                for g in ("head", "mid", "tail"):
                    mk = t_grp == g
                    if not mk.any():
                        r[f"recall_{g}"] = float("nan"); continue
                    ng = pd.Series(1, index=t_user[mk]).groupby(level=0).sum()
                    hg = pd.Series(hit[mk].astype(int), index=t_user[mk]).groupby(level=0).sum()
                    r[f"recall_{g}"] = float((hg / ng).mean())
            rows.append(r)
    return pd.DataFrame(rows)
