"""Task 2.3 – BPR-MF and LightGCN (ID only). Uniform negatives, BPR loss, L2 on batch embeddings.
Edges come from the stage's graph_edges.parquet (positives only)."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from scipy import sparse

from recsys.data.loaders import EdgeDataset
from recsys.models.torch_base import TorchRecommender


class _Emb(nn.Module):
    def __init__(self, nu, ni, d, layers=0, adj=None):
        super().__init__()
        self.U = nn.Embedding(nu, d); self.I = nn.Embedding(ni, d)
        nn.init.normal_(self.U.weight, std=0.1); nn.init.normal_(self.I.weight, std=0.1)
        self.layers, self.adj, self.nu = layers, adj, nu

    def tables(self):
        if self.layers == 0:
            return self.U.weight, self.I.weight
        x = torch.cat([self.U.weight, self.I.weight]); out = [x]
        for _ in range(self.layers):
            x = torch.sparse.mm(self.adj, x); out.append(x)
        x = torch.stack(out).mean(0)
        return x[:self.nu], x[self.nu:]


class BPRMF(TorchRecommender):
    name = "bpr_mf"
    LAYERS = 0
    DEFAULTS = {**TorchRecommender.DEFAULTS, "d": 64, "wd": 1e-4, "epochs": 100, "patience": 10, "eval_every": 2}

    def _adj(self):
        return None

    def _build(self):
        D = self.data
        ed = EdgeDataset(D.dir)
        self.u = torch.as_tensor(ed.u, device=self.dev); self.i = torch.as_tensor(ed.i, device=self.dev)
        cat = np.flatnonzero(D.catalog)
        self.cat = torch.as_tensor(cat, device=self.dev)
        self.net = _Emb(D.n_users, D.n_items + 1, self.cfg["d"], self.LAYERS, self._adj()).to(self.dev)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=self.cfg["lr"])
        self.Ue = self.Ie = None

    def _epoch(self, e):
        n = len(self.u); perm = torch.randperm(n, device=self.dev); tot = 0.0
        B = self.cfg["batch"]
        for a in range(0, n, B):
            ix = perm[a:a + B]
            u, p = self.u[ix], self.i[ix]
            ng = self.cat[torch.randint(len(self.cat), (len(ix),), device=self.dev)]
            Ut, It = self.net.tables()
            eu, ep, en = Ut[u], It[p], It[ng]
            loss = -F.logsigmoid((eu * ep).sum(1) - (eu * en).sum(1)).mean()
            reg = self.cfg["wd"] * (self.net.U(u).pow(2).sum() + self.net.I(p).pow(2).sum() + self.net.I(ng).pow(2).sum()) / len(ix)
            self.opt.zero_grad(); (loss + reg).backward(); self.opt.step(); tot += float(loss.detach()) * len(ix)
        return tot / n

    @torch.no_grad()
    def _eval_mode(self):
        self.Ue, self.Ie = [t.detach() for t in self.net.tables()]

    @torch.no_grad()
    def _score(self, u):
        return (self.Ue[torch.as_tensor(u, device=self.dev)] @ self.Ie.T).float().cpu().numpy()


class LightGCN(BPRMF):
    name = "lightgcn"
    DEFAULTS = {**BPRMF.DEFAULTS, "layers": 3, "batch": 4096}

    @property
    def LAYERS(self):
        return int(self.cfg["layers"])

    def _adj(self):
        D = self.data
        e = D.fit[D.fit.label == "pos"]
        nu, ni = D.n_users, D.n_items + 1
        R = sparse.csr_matrix((np.ones(len(e), "float32"), (e.user_idx, e.item_idx)), shape=(nu, ni))
        A = sparse.bmat([[None, R], [R.T, None]]).tocsr()
        deg = np.asarray(A.sum(1)).ravel()
        dinv = np.where(deg > 0, np.power(np.maximum(deg, 1), -0.5), 0)
        A = sparse.diags(dinv) @ A @ sparse.diags(dinv)
        A = A.tocoo()
        idx = torch.as_tensor(np.vstack([A.row, A.col]), dtype=torch.long)
        return torch.sparse_coo_tensor(idx, torch.as_tensor(A.data, dtype=torch.float32), A.shape).coalesce().to(self.dev)
