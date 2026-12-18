"""Task 2.5 – content baselines. Item vectors come from item_text / BGE-M3 (static metadata, global by design);
the user profile uses only the stage's fit positives, weighted by w (5 -> 1.0, 4 -> 0.6)."""
import numpy as np
import pandas as pd
from scipy import sparse

from recsys.models.base import Recommender


class BGEKNN(Recommender):
    name = "bge_knn"

    def _fit(self):
        self.T = np.load(self.data.ds_dir / "embeddings/item_content_bge-m3.npy").astype("float32")

    def _score(self, u):
        prof = self.data.X_w[u] @ self.T
        return np.asarray(prof) @ self.T.T

    def _state(self):
        return {}

    def _set_state(self, st):
        self._fit()


class TFIDFKNN(Recommender):
    name = "tfidf_knn"
    DEFAULTS = {"min_df": 2}

    def _fit(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        it = pd.read_parquet(self.data.ds_dir / "item_text.parquet", columns=["item_idx", "text"]).sort_values("item_idx")
        texts = [""] * (self.data.n_items + 1)
        for i, t in zip(it.item_idx, it.text):
            texts[i] = t
        v = TfidfVectorizer(sublinear_tf=True, stop_words="english", min_df=self.cfg["min_df"])
        M = v.fit_transform(texts).tocsr().astype("float32")
        self.M = sparse.csr_matrix(M)

    def _score(self, u):
        prof = self.data.X_w[u] @ self.M
        return np.asarray((prof @ self.M.T).todense())

    def _set_state(self, st):
        self._fit()
