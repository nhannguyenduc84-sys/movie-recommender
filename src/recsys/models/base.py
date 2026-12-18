"""Task 2.1 – Recommender contract (plan 5.2) and the per-stage data view every model reads.

A model may only look at `fit.parquet` + the stage statistics inside `split_dir` (rule 1 in CLAUDE.md).
`cfg` is a plain dict (decision D-014); defaults live in each model's `DEFAULTS`.
"""
from __future__ import annotations

import pickle
from abc import ABC, abstractmethod
from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd
from scipy import sparse


class StageData:
    """Read-only view of one (protocol, stage) directory."""

    def __init__(self, split_dir: Path):
        self.dir = Path(split_dir)
        self.ds_dir = self.dir.parents[2]
        self.fit = pd.read_parquet(self.dir / "fit.parquet")
        self.item_stats = pd.read_parquet(self.dir / "item_stats.parquet")
        items = pd.read_parquet(self.ds_dir / "items.parquet", columns=["item_idx", "in_eval_catalog"])
        self.n_items = int(items.item_idx.max())
        self.n_users = int(pd.read_parquet(self.ds_dir / "users.parquet", columns=["user_idx"]).user_idx.max()) + 1
        self.catalog = np.zeros(self.n_items + 1, bool)
        self.catalog[items.item_idx[items.in_eval_catalog].to_numpy()] = True
        pos = self.fit[self.fit.label == "pos"]
        shape = (self.n_users, self.n_items + 1)
        self.X_w = sparse.csr_matrix((pos.w.to_numpy("float32"), (pos.user_idx, pos.item_idx)), shape=shape)
        self.X = sparse.csr_matrix((np.ones(len(pos), "float32"), (pos.user_idx, pos.item_idx)), shape=shape)
        self.n_fit = np.bincount(self.fit.user_idx, minlength=self.n_users)
        self.pop_pos = self.item_stats.set_index("item_idx").pop_pos.reindex(range(self.n_items + 1), fill_value=0).to_numpy()

    def seq_train(self) -> pd.DataFrame:
        return pd.read_parquet(self.dir / "seq_train.parquet")

    def seq_eval(self) -> pd.DataFrame:
        return pd.read_parquet(self.dir / "seq_eval.parquet")


class Recommender(ABC):
    name: str = "base"
    DEFAULTS: ClassVar[dict] = {}

    def __init__(self, **cfg):
        self.cfg = {**self.DEFAULTS, **cfg}
        self.data: StageData | None = None

    # ---- training -------------------------------------------------------------------------------------
    def fit(self, split_dir: Path, cfg: dict | None = None) -> Recommender:
        self.cfg.update(cfg or {})
        self.data = StageData(split_dir)
        self._fit()
        return self

    @abstractmethod
    def _fit(self) -> None: ...

    @abstractmethod
    def _score(self, user_idx: np.ndarray) -> np.ndarray:
        """(B, N+1) float32 raw scores; any value in column 0."""

    # ---- inference ------------------------------------------------------------------------------------
    def score_all(self, user_idx: np.ndarray) -> np.ndarray:
        """(B, N+1) scores, column 0 = -inf. Users without fit history fall back to popularity (MostPop)."""
        user_idx = np.asarray(user_idx)
        s = np.asarray(self._score(user_idx), dtype="float32").copy()
        cold = self.data.n_fit[user_idx] == 0
        if cold.any():
            s[cold] = self.data.pop_pos.astype("float32")
        s[:, 0] = -np.inf
        return s

    def score(self, user_idx: np.ndarray, item_idx: np.ndarray) -> np.ndarray:
        user_idx, item_idx = np.asarray(user_idx), np.asarray(item_idx)
        uu, inv = np.unique(user_idx, return_inverse=True)
        return self.score_all(uu)[inv, item_idx]

    # ---- persistence ----------------------------------------------------------------------------------
    def _state(self) -> dict:
        return {}

    def _set_state(self, state: dict) -> None:
        pass

    def save(self, out_dir: Path) -> None:
        out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / f"{self.name}.pkl", "wb") as f:
            pickle.dump({"cfg": self.cfg, "split_dir": str(self.data.dir), "state": self._state()}, f)

    @classmethod
    def load(cls, out_dir: Path) -> Recommender:
        with open(Path(out_dir) / f"{cls.name}.pkl", "rb") as f:
            d = pickle.load(f)
        m = cls(**d["cfg"])
        m.data = StageData(Path(d["split_dir"]))
        m._set_state(d["state"])
        return m
