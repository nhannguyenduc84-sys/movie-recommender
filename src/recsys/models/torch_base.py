"""Shared training loop for torch models. Epoch count is fixed by cfg['epochs']; the tuning runner may attach a
`callback(model, epoch) -> metric` (evaluated on the *meta* stage target only) to early-stop and restore the best epoch.
At val/test stages no callback is attached: the epoch count chosen on meta is reused (never peeks at the stage target)."""
from __future__ import annotations

import copy

import numpy as np
import torch

from recsys.models.base import Recommender


def set_seed(seed: int):
    np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


class TorchRecommender(Recommender):
    DEFAULTS = {"seed": 2026, "epochs": 50, "lr": 1e-3, "batch": 4096, "wd": 0.0, "patience": 10, "eval_every": 1}

    def __init__(self, **cfg):
        super().__init__(**cfg)
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.callback = None
        self.best_epoch = None
        self.history = []

    def _build(self): ...                  # create self.net / optimizer / data
    def _epoch(self, e: int) -> float: ... # one training epoch -> mean loss
    def _eval_mode(self): ...              # prepare inference caches (e.g. propagated embeddings)

    def _fit(self):
        set_seed(self.cfg["seed"])
        self._build()
        best, best_state, bad, self.history = -1.0, None, 0, []
        for e in range(1, int(self.cfg["epochs"]) + 1):
            self.net.train()
            loss = self._epoch(e)
            m = None
            if self.callback is not None and e % self.cfg["eval_every"] == 0:
                self.net.eval(); self._eval_mode()
                m = self.callback(self, e)
                if m > best:
                    best, bad, self.best_epoch = m, 0, e
                    best_state = copy.deepcopy(self.net.state_dict())
                else:
                    bad += self.cfg["eval_every"]
                    if bad >= self.cfg["patience"]:
                        self.history.append((e, loss, m)); break
            self.history.append((e, loss, m))
        if best_state is not None:
            self.net.load_state_dict(best_state)
        else:
            self.best_epoch = int(self.cfg["epochs"])
        self.net.eval(); self._eval_mode()

    def _state(self):
        return {"net": {k: v.cpu() for k, v in self.net.state_dict().items()}}

    def _set_state(self, st):
        self._build(); self.net.load_state_dict(st["net"]); self.net.eval(); self._eval_mode()
