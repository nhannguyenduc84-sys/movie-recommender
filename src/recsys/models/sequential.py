"""Task 2.4 – GRU4Rec and SASRec baselines. Full-softmax cross-entropy over the item catalog (D-014); inputs are all
fit events in time order (neutral/negative included, as in the plan); loss only where the next item is positive
(`loss_mask`). Inference reads seq_eval (left-padded, length max_len)."""
import math

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from recsys.data.loaders import SeqEvalDataset, SeqTrainDataset
from recsys.models.torch_base import TorchRecommender


class _GRU(nn.Module):
    def __init__(self, n_items1, d, dropout):
        super().__init__()
        self.emb = nn.Embedding(n_items1, d, padding_idx=0)
        self.gru = nn.GRU(d, d, batch_first=True)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h, _ = self.gru(self.drop(self.emb(x)))
        return self.drop(h)

    def logits(self, h):
        return h @ self.emb.weight.T


class _SAS(nn.Module):
    def __init__(self, n_items1, d, blocks, heads, dropout, max_len):
        super().__init__()
        self.emb = nn.Embedding(n_items1, d, padding_idx=0)
        self.pos = nn.Embedding(max_len, d)
        layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=d * 2, dropout=dropout, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, blocks, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)
        self.d, self.heads = d, heads
        self.register_buffer("causal", torch.triu(torch.ones(max_len, max_len, dtype=torch.bool), 1), persistent=False)

    def forward(self, x):
        L = x.shape[1]
        pad = x == 0
        h = self.drop(self.emb(x) * math.sqrt(self.d) + self.pos(torch.arange(L, device=x.device))[None])
        h = h * (~pad).unsqueeze(-1)
        # a key is masked if it lies in the future or is padding; the diagonal is always allowed so padded queries
        # attend to themselves (no all-masked rows -> no NaN); their outputs are never used (loss_mask / last position)
        eye = torch.eye(L, dtype=torch.bool, device=x.device)
        mask = self.causal[:L, :L][None] | (pad[:, None, :] & ~eye[None])
        mask = mask.repeat_interleave(self.heads, 0)
        h = self.enc(h, mask=mask)
        return self.norm(h)

    def logits(self, h):
        return h @ self.emb.weight.T


class _SeqBase(TorchRecommender):
    DEFAULTS = {**TorchRecommender.DEFAULTS, "d": 64, "dropout": 0.2, "batch": 256, "epochs": 200, "patience": 20,
                "eval_every": 5, "max_len": 200, "wd": 0.0}

    def _make(self):
        raise NotImplementedError

    def _build(self):
        D = self.data
        self.tr = SeqTrainDataset(D.dir, self.cfg["max_len"])
        self.X = torch.as_tensor(self.tr.x, device=self.dev); self.Y = torch.as_tensor(self.tr.y, device=self.dev)
        self.M = torch.as_tensor(self.tr.m, device=self.dev)
        self.net = self._make().to(self.dev)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=self.cfg["lr"], weight_decay=self.cfg["wd"])
        self.catmask = torch.as_tensor(~D.catalog, device=self.dev)
        ev = SeqEvalDataset(D.dir)
        self.ev_users = ev.users
        self.ev_x = torch.as_tensor(ev.x, device=self.dev)
        self.ev_row = {int(u): r for r, u in enumerate(ev.users)}

    def _epoch(self, e):
        n = len(self.X); perm = torch.randperm(n, device=self.dev); tot, cnt = 0.0, 0.0
        B = self.cfg["batch"]
        for a in range(0, n, B):
            ix = perm[a:a + B]
            x, y, m = self.X[ix], self.Y[ix], self.M[ix]
            lg = self.net.logits(self.net(x))
            lg[..., 0] = -1e9
            loss = (F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1), reduction="none") * m.reshape(-1)).sum() / m.sum().clamp(min=1)
            self.opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), 5.0)
            self.opt.step(); tot += float(loss) * float(m.sum()); cnt += float(m.sum())
        return tot / max(cnt, 1)

    def _eval_mode(self):
        pass

    @torch.no_grad()
    def _score(self, u):
        out = np.zeros((len(u), self.data.n_items + 1), "float32")
        rows = [(i, self.ev_row[int(x)]) for i, x in enumerate(u) if int(x) in self.ev_row]
        if not rows:
            return out
        for a in range(0, len(rows), 512):
            ch = rows[a:a + 512]
            x = self.ev_x[[r for _, r in ch]]
            h = self.net(x)[:, -1]
            out[[i for i, _ in ch]] = self.net.logits(h).float().cpu().numpy()
        return out


class GRU4Rec(_SeqBase):
    name = "gru4rec"

    def _make(self):
        return _GRU(self.data.n_items + 1, self.cfg["d"], self.cfg["dropout"])


class SASRec(_SeqBase):
    name = "sasrec"
    DEFAULTS = {**_SeqBase.DEFAULTS, "blocks": 2, "heads": 2}

    def _make(self):
        return _SAS(self.data.n_items + 1, self.cfg["d"], self.cfg["blocks"], self.cfg["heads"], self.cfg["dropout"],
                    self.cfg["max_len"])
