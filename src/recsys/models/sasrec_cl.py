"""Task 3.4 – SASRec-CL (branch 2): SASRec + content embedding + rating embedding + CoSeRec contrastive loss.

    item table   E_i = m_i * e_ID_i + W t_i           (m_i = 1 iff item has fit interactions; cold item -> W t_i only)
    input token  E_{x_j} + r(rating_j) + pos_j         (neutral/negative events stay in the input, as in plan 2.3)
    L = L_next (full-softmax CE, only where the next item is positive: loss_mask) + beta * L_cl
    L_cl = symmetric InfoNCE (in-batch negatives, temperature tau_cl) between the last hidden state of two
           CoSeRec-lite augmented views of the same user's input sequence.
Everything uses seq_train/seq_eval of the stage (rule 1).  Ablation switches: cl_beta=0 (A5), ops=(crop,mask,reorder)
(A6), nbr_source=cooc|content (A7), use_rating=False / neutral handling is a data-level choice (A9)."""
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from recsys.augment.coserec import OPS, augment, neighbor_table
from recsys.data.loaders import SeqEvalDataset, SeqTrainDataset, left_pad
from recsys.models.torch_base import TorchRecommender


class _Net(nn.Module):
    def __init__(self, n1, d, blocks, heads, dropout, max_len, T, has_id, use_content, use_rating):
        super().__init__()
        self.I = nn.Embedding(n1, d)
        nn.init.normal_(self.I.weight, std=0.02)
        self.W = nn.Linear(T.shape[1], d, bias=False) if use_content else None
        self.R = nn.Embedding(6, d, padding_idx=0) if use_rating else None
        self.pos = nn.Embedding(max_len, d)
        layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=d * 2, dropout=dropout, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, blocks, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d); self.drop = nn.Dropout(dropout)
        self.d, self.heads = d, heads
        self.register_buffer("T", T, persistent=False)
        self.register_buffer("has_id", has_id, persistent=False)
        self.register_buffer("causal", torch.triu(torch.ones(max_len, max_len, dtype=torch.bool), 1), persistent=False)

    def table(self):
        e = self.I.weight * self.has_id
        if self.W is not None:
            e = e + self.W(self.T)
        return torch.cat([torch.zeros_like(e[:1]), e[1:]])     # row 0 = padding

    def forward(self, x, r, table=None):
        table = self.table() if table is None else table
        L = x.shape[1]; pad = x == 0
        h = table[x] * math.sqrt(self.d)
        if self.R is not None:
            h = h + self.R(r)
        h = self.drop(h + self.pos(torch.arange(L, device=x.device))[None]) * (~pad).unsqueeze(-1)
        eye = torch.eye(L, dtype=torch.bool, device=x.device)
        mask = (self.causal[:L, :L][None] | (pad[:, None, :] & ~eye[None])).repeat_interleave(self.heads, 0)
        return self.norm(self.enc(h, mask=mask))


def info_nce(z1, z2, tau):
    z1, z2 = F.normalize(z1, dim=-1), F.normalize(z2, dim=-1)
    B = len(z1)
    lg = torch.cat([z1, z2]) @ torch.cat([z1, z2]).T / tau
    lg.fill_diagonal_(-1e9)
    tgt = torch.cat([torch.arange(B, 2 * B), torch.arange(0, B)]).to(z1.device)
    return F.cross_entropy(lg, tgt)


class SASRecCL(TorchRecommender):
    name = "sasrec_cl"
    DEFAULTS = {**TorchRecommender.DEFAULTS, "d": 64, "blocks": 2, "heads": 2, "dropout": 0.2, "lr": 1e-3, "batch": 256,
                "epochs": 200, "patience": 20, "eval_every": 5, "max_len": 200, "wd": 0.0, "cl_beta": 0.1,
                "tau_cl": 1.0, "ops": list(OPS), "nbr_source": "mixed", "use_content": True, "use_rating": True,
                "aug_ratio": 0.3, "eta": 0.6, "gamma": 0.3, "beta_reorder": 0.2}

    def _build(self):
        D, c = self.data, self.cfg
        tr = SeqTrainDataset(D.dir, c["max_len"])
        self.tr = tr
        self.X = torch.as_tensor(tr.x, device=self.dev); self.Y = torch.as_tensor(tr.y, device=self.dev)
        self.M = torch.as_tensor(tr.m, device=self.dev); self.Rt = torch.as_tensor(tr.r, device=self.dev)
        T = torch.as_tensor(np.load(D.ds_dir / "embeddings/item_content_bge-m3.npy").astype("float32"), device=self.dev)
        seen = np.zeros(D.n_items + 1, "float32"); seen[D.fit.item_idx.unique()] = 1
        has_id = torch.as_tensor(seen, device=self.dev).unsqueeze(1)
        self.net = _Net(D.n_items + 1, c["d"], c["blocks"], c["heads"], c["dropout"], c["max_len"], T, has_id,
                        c["use_content"], c["use_rating"]).to(self.dev)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=c["lr"], weight_decay=c["wd"])
        self.catmask = torch.as_tensor(~D.catalog, device=self.dev)
        ev = SeqEvalDataset(D.dir)
        self.ev_x = torch.as_tensor(ev.x, device=self.dev); self.ev_r = torch.as_tensor(ev.r, device=self.dev)
        self.ev_row = {int(u): r for r, u in enumerate(ev.users)}
        # unpadded per-user inputs for augmentation
        self.raw = [(row[row > 0], rr[row > 0]) for row, rr in zip(tr.x, tr.r)]
        self.nbr = neighbor_table(D.dir, c["nbr_source"]) if c["cl_beta"] > 0 else None
        self.rng = np.random.default_rng(c["seed"])
        self.acfg = {"eta": c["eta"], "gamma": c["gamma"], "beta": c["beta_reorder"], "ratio": c["aug_ratio"]}

    def _views(self, ix):
        c, L = self.cfg, self.cfg["max_len"]
        out = []
        for _ in range(2):
            its, rts = zip(*(augment(*self.raw[i], self.rng, self.nbr, c["ops"], self.acfg, L) for i in ix))
            out.append((torch.as_tensor(left_pad(its, L), device=self.dev), torch.as_tensor(left_pad(rts, L), device=self.dev)))
        return out

    def _epoch(self, e):
        c = self.cfg
        n = len(self.X); perm = torch.randperm(n, device=self.dev); tot, cnt = 0.0, 0.0
        for a in range(0, n, c["batch"]):
            ix = perm[a:a + c["batch"]]
            x, y, m, r = self.X[ix], self.Y[ix], self.M[ix], self.Rt[ix]
            tab = self.net.table()
            lg = self.net(x, r, tab) @ tab.T
            lg[..., 0] = -1e9
            nxt = (F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1), reduction="none") * m.reshape(-1)).sum() / m.sum().clamp(min=1)
            loss = nxt
            if c["cl_beta"] > 0 and len(ix) > 1:
                (x1, r1), (x2, r2) = self._views(ix.cpu().numpy())
                loss = loss + c["cl_beta"] * info_nce(self.net(x1, r1, tab)[:, -1], self.net(x2, r2, tab)[:, -1], c["tau_cl"])
            self.opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), 5.0); self.opt.step()
            tot += float(nxt.detach()) * float(m.sum()); cnt += float(m.sum())
        return tot / max(cnt, 1)

    def _eval_mode(self):
        pass

    @torch.no_grad()
    def _logits(self, x, r):
        tab = self.net.table()
        return (self.net(x, r, tab)[:, -1] @ tab.T).float().cpu().numpy()

    @torch.no_grad()
    def _score(self, u):
        out = np.zeros((len(u), self.data.n_items + 1), "float32")
        rows = [(i, self.ev_row[int(x)]) for i, x in enumerate(u) if int(x) in self.ev_row]
        for a in range(0, len(rows), 512):
            ch = rows[a:a + 512]; rr = [r for _, r in ch]
            out[[i for i, _ in ch]] = self._logits(self.ev_x[rr], self.ev_r[rr])
        return out

    @torch.no_grad()
    def score_history(self, items, ratings):
        """Inductive scoring of an arbitrary (short) history -> (N+1,) logits. Used for cold users (n_obs>0)."""
        L = self.cfg["max_len"]
        x = torch.as_tensor(left_pad([items], L), device=self.dev); r = torch.as_tensor(left_pad([ratings], L), device=self.dev)
        return self._logits(x, r)[0]


class SASRecNoCL(SASRecCL):
    """Ablation A5: same architecture (content + rating embedding) but no contrastive loss."""
    name = "sasrec_cl_b0"
    DEFAULTS = {**SASRecCL.DEFAULTS, "cl_beta": 0.0}
