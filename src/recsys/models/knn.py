"""Task 2.2 – ItemKNN (cosine) and EASE^R on the positive user-item matrix of the stage's fit."""
import numpy as np
from scipy import sparse

from recsys.models.base import Recommender


class ItemKNN(Recommender):
    name = "itemknn"
    DEFAULTS = {"k": 100, "shrink": 0.0}

    def _fit(self):
        X = self.data.X
        G = (X.T @ X).toarray().astype("float32")
        n = np.diag(G).copy()
        S = G / (np.sqrt(np.outer(n, n)) + self.cfg["shrink"] + 1e-9)
        np.fill_diagonal(S, 0)
        k = min(int(self.cfg["k"]), S.shape[1] - 1)
        idx = np.argpartition(-S, k, axis=1)[:, :k]
        keep = np.zeros_like(S, dtype=bool)
        np.put_along_axis(keep, idx, True, 1)
        self.S = sparse.csr_matrix(np.where(keep, S, 0).astype("float32"))

    def _score(self, u):
        return (self.data.X[u] @ self.S.T).toarray()

    def _state(self):
        return {"S": self.S}

    def _set_state(self, st):
        self.S = st["S"]


class EASE(Recommender):
    name = "ease"
    DEFAULTS = {"lam": 500.0}

    def _fit(self):
        X = self.data.X
        G = (X.T @ X).toarray().astype("float64")
        G[np.diag_indices_from(G)] += self.cfg["lam"]
        P = np.linalg.inv(G)
        B = -P / np.diag(P)
        B[np.diag_indices_from(B)] = 0
        self.B = B.astype("float32")

    def _score(self, u):
        return np.asarray(self.data.X[u] @ self.B)

    def _state(self):
        return {"B": self.B}

    def _set_state(self, st):
        self.B = st["B"]
