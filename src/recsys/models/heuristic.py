"""Task 2.2 – heuristic baselines: MostPop, RecentPop, Random. Statistics come from the stage's item_stats."""
import numpy as np

from recsys.models.base import Recommender


class MostPop(Recommender):
    name = "mostpop"

    def _fit(self):
        self.s = self.data.pop_pos.astype("float32")

    def _score(self, u):
        return np.broadcast_to(self.s, (len(u), len(self.s)))

    def _state(self):
        return {"s": self.s}

    def _set_state(self, st):
        self.s = st["s"]


class RecentPop(MostPop):
    """Interactions in the last 30 days of fit (recent_pop_30d); long-run pop breaks ties."""
    name = "recentpop"

    def _fit(self):
        st = self.data.item_stats.set_index("item_idx")[["recent_pop_30d", "pop"]].reindex(range(self.data.n_items + 1), fill_value=0)
        self.s = (st.recent_pop_30d.to_numpy() + 1e-6 * st["pop"].to_numpy() / max(1, st["pop"].max())).astype("float32")


class Random(MostPop):
    name = "random"
    DEFAULTS = {"seed": 2026}

    def _fit(self):
        self.s = np.zeros(self.data.n_items + 1, "float32")

    def _score(self, u):
        out = np.empty((len(u), self.data.n_items + 1), "float32")
        for r, x in enumerate(u):   # per-user stream: independent of batching
            out[r] = np.random.default_rng([self.cfg["seed"], int(x)]).random(self.data.n_items + 1)
        return out
