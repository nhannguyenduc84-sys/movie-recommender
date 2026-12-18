"""Task 3.1 – CA-LightGCN (branch 1). Content-aware LightGCN:

    e_i^0 = m_i * drop(e_ID_i) + MLP(t_i)          (t_i = BGE-M3 vector, static metadata -> global by design)
    e_u^0 = e_ID_u
    propagation = LightGCN (symmetric-normalised bipartite adjacency of the stage's positive edges, mean over layers)
    score = cos(e_u, e_i)

* ID-dropout: during training the ID part of each item is zeroed with prob. `id_dropout` (per step), so the content
  path must carry signal alone -> usable for cold items (e_ID = 0).  With `cold_sim` (default) a dropped item is also cut
  from the propagation (final embedding = e^0 only), i.e. trained exactly as it is scored when cold (D-017).  `m_i` = 1 iff the item has >= 1 edge in fit, so a
  cold item always has e_ID = 0 (also at inference).
* Loss: sampled softmax with temperature `tau`, `n_neg` negatives per positive, a fraction `p_hard` of them drawn from
  the user's own hard negatives (rating <= 2 in fit) when the user has any, the rest uniform over the catalog.
  Each positive is weighted by `w_ui` (1.0 / 0.6) unless `w_uniform`.
* Ablation switches: use_content=False (A1), id_dropout=0 (A2), w_uniform=True (A3), p_hard=0 (A4).
All statistics come from the stage's fit (rule 1)."""
import numpy as np
import torch
import torch.nn.functional as F
from scipy import sparse
from torch import nn

from recsys.models.torch_base import TorchRecommender


class _Net(nn.Module):
    def __init__(self, nu, n1, d, layers, adj, T, has_id, deg_item, use_content, hidden):
        super().__init__()
        self.U = nn.Embedding(nu, d)
        self.I = nn.Embedding(n1, d)
        nn.init.normal_(self.U.weight, std=0.1); nn.init.normal_(self.I.weight, std=0.1)
        self.use_content = use_content
        self.mlp = nn.Sequential(nn.Linear(T.shape[1], hidden), nn.GELU(), nn.Linear(hidden, d)) if use_content else None
        self.register_buffer("T", T, persistent=False)
        self.register_buffer("has_id", has_id, persistent=False)        # (n1,1) float
        self.register_buffer("isolated", (deg_item == 0).float().unsqueeze(1), persistent=False)
        self.layers, self.adj, self.nu = layers, adj, nu

    def item0(self, id_drop: float = 0.0):
        e = self.I.weight * self.has_id
        keep = None
        if self.training and id_drop > 0:
            keep = (torch.rand(e.shape[0], 1, device=e.device) >= id_drop).float()
            e = e * keep
        if self.use_content:
            e = e + self.mlp(self.T)
        return e, keep

    def tables(self, id_drop: float = 0.0, cold_sim: bool = False):
        i0, keep = self.item0(id_drop)
        x = torch.cat([self.U.weight, i0]); out = [x]
        for _ in range(self.layers):
            x = torch.sparse.mm(self.adj, x); out.append(x)
        x = torch.stack(out).mean(0)
        u, i = x[:self.nu], x[self.nu:]
        cut = self.isolated.bool()                           # items without edges: no propagation signal -> layer 0 only
        if cold_sim and keep is not None:                    # training: a dropped item behaves exactly like a cold item
            cut = cut | (keep == 0)
        i = torch.where(cut, i0, i)
        return u, i


class CALightGCN(TorchRecommender):
    name = "lightgcn_ca"
    DEFAULTS = {**TorchRecommender.DEFAULTS, "d": 64, "layers": 3, "lr": 1e-3, "batch": 4096, "tau": 0.15,
                "n_neg": 64, "p_hard": 0.25, "id_dropout": 0.2, "wd": 1e-4, "epochs": 200, "patience": 10,
                "eval_every": 2, "hidden": 256, "use_content": True, "w_uniform": False, "cold_sim": True}

    def _adj(self):
        D = self.data
        e = D.fit[D.fit.label == "pos"]
        nu, n1 = D.n_users, D.n_items + 1
        R = sparse.csr_matrix((np.ones(len(e), "float32"), (e.user_idx, e.item_idx)), shape=(nu, n1))
        A = sparse.bmat([[None, R], [R.T, None]]).tocsr()
        deg = np.asarray(A.sum(1)).ravel()
        dinv = np.where(deg > 0, np.power(np.maximum(deg, 1), -0.5), 0)
        A = (sparse.diags(dinv) @ A @ sparse.diags(dinv)).tocoo()
        idx = torch.as_tensor(np.vstack([A.row, A.col]), dtype=torch.long)
        adj = torch.sparse_coo_tensor(idx, torch.as_tensor(A.data, dtype=torch.float32), A.shape).coalesce().to(self.dev)
        return adj, np.asarray(R.sum(0)).ravel()

    def _build(self):
        D, c = self.data, self.cfg
        adj, deg_item = self._adj()
        T = torch.as_tensor(np.load(D.ds_dir / "embeddings/item_content_bge-m3.npy").astype("float32"), device=self.dev)
        di = torch.as_tensor(deg_item, device=self.dev)
        self.net = _Net(D.n_users, D.n_items + 1, c["d"], int(c["layers"]), adj, T, (di > 0).float().unsqueeze(1), di,
                        c["use_content"], c["hidden"]).to(self.dev)
        e = D.fit[D.fit.label == "pos"]
        self.u = torch.as_tensor(e.user_idx.to_numpy("int64"), device=self.dev)
        self.i = torch.as_tensor(e.item_idx.to_numpy("int64"), device=self.dev)
        self.w = torch.ones(len(e), device=self.dev) if c["w_uniform"] else torch.as_tensor(e.w.to_numpy("float32"), device=self.dev)
        self.cat = torch.as_tensor(np.flatnonzero(D.catalog), device=self.dev)
        # per-user hard negatives (rating <= 2 in fit) as CSR on the device
        ng = D.fit[D.fit.label == "neg"].sort_values("user_idx")
        cnt = np.bincount(ng.user_idx, minlength=D.n_users)
        self.nptr = torch.as_tensor(np.concatenate([[0], np.cumsum(cnt)]), device=self.dev)
        self.nitem = torch.as_tensor(ng.item_idx.to_numpy("int64"), device=self.dev)
        self.ncnt = torch.as_tensor(cnt, device=self.dev)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=c["lr"])
        self.Ue = self.Ie = None

    def _negatives(self, u):
        B, K, ph = len(u), int(self.cfg["n_neg"]), float(self.cfg["p_hard"])
        neg = self.cat[torch.randint(len(self.cat), (B, K), device=self.dev)]
        if ph > 0 and len(self.nitem):
            c = self.ncnt[u]
            r = (torch.rand(B, K, device=self.dev) * c.unsqueeze(1)).long().clamp(max=(c.unsqueeze(1) - 1).clamp(min=0))
            hard = self.nitem[(self.nptr[u].unsqueeze(1) + r).clamp(max=len(self.nitem) - 1)]
            use = (torch.rand(B, K, device=self.dev) < ph) & (c > 0).unsqueeze(1)
            neg = torch.where(use, hard, neg)
        return neg

    def _epoch(self, e):
        c = self.cfg
        n = len(self.u); perm = torch.randperm(n, device=self.dev); tot = 0.0
        B = int(c["batch"])
        for a in range(0, n, B):
            ix = perm[a:a + B]
            u, p, w = self.u[ix], self.i[ix], self.w[ix]
            Ut, It = self.net.tables(float(c["id_dropout"]), bool(c["cold_sim"]))
            Ut, It = F.normalize(Ut, dim=-1), F.normalize(It, dim=-1)
            neg = self._negatives(u)
            eu = Ut[u]
            pos_l = (eu * It[p]).sum(-1, keepdim=True)
            neg_l = torch.einsum("bd,bkd->bk", eu, It[neg])
            neg_l = neg_l.masked_fill(neg == p.unsqueeze(1), -1e4)
            lg = torch.cat([pos_l, neg_l], 1) / c["tau"]
            loss = (F.cross_entropy(lg, torch.zeros(len(u), dtype=torch.long, device=self.dev), reduction="none") * w).sum() / w.sum()
            reg = c["wd"] * (self.net.U(u).pow(2).sum() + self.net.I(p).pow(2).sum()) / len(u)
            self.opt.zero_grad(); (loss + reg).backward(); self.opt.step()
            tot += float(loss.detach()) * len(u)
        return tot / n

    @torch.no_grad()
    def _eval_mode(self):
        Ut, It = self.net.tables(0.0)
        self.Ue, self.Ie = F.normalize(Ut, dim=-1), F.normalize(It, dim=-1)

    @torch.no_grad()
    def _score(self, u):
        return (self.Ue[torch.as_tensor(u, device=self.dev)] @ self.Ie.T).float().cpu().numpy()

    @torch.no_grad()
    def item_table(self):
        """Final normalised item embeddings (N+1, d) – used by cold-item evaluation and fold-in."""
        return self.Ie
