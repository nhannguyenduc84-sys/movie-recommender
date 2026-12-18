"""Task 2.6 – baseline protocol runner. Hyper-parameters (and epochs of torch models) are tuned on the *meta* stage
only; the chosen config is then refit on the *val* stage (epochs fixed, never peeking at the val target) and scored.
The *test* stage runs only through `final_test`, once, with 5 seeds (CLAUDE.md rule 2)."""
from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import pandas as pd

from recsys.eval.evaluator import evaluate, evaluate_arrays
from recsys.eval.export import export_topk, topk_arrays
from recsys.utils.io import ROOT, processed

METRICS = ["Recall@10", "Recall@20", "NDCG@10", "NDCG@20", "MRR@10", "Precision@10", "MAP@10", "NDCG@20_gain",
           "Coverage@10", "APLT@10", "Gini@10", "Recall@20_head", "Recall@20_mid", "Recall@20_tail"]


def grid(**axes):
    ks = list(axes)
    return [dict(zip(ks, v)) for v in itertools.product(*axes.values())]


def registry():
    from recsys.models.content_knn import BGEKNN, TFIDFKNN
    from recsys.models.content_rocchio import ContentRocchio
    from recsys.models.heuristic import MostPop, Random, RecentPop
    from recsys.models.knn import EASE, ItemKNN
    R = {"mostpop": (MostPop, [{}]), "recentpop": (RecentPop, [{}]), "random": (Random, [{}]),
         "itemknn": (ItemKNN, grid(k=[20, 50, 100, 200, 400], shrink=[0.0, 10.0])),
         "ease": (EASE, grid(lam=[100.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0])),
         "bge_knn": (BGEKNN, [{}]), "tfidf_knn": (TFIDFKNN, [{}]),
         "content_rocchio": (ContentRocchio, grid(lam_pop=[0.0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2], gamma=[0.0, 0.15, 0.5]))}
    try:
        from recsys.models.mf_graph import BPRMF, LightGCN
        from recsys.models.sequential import GRU4Rec, SASRec
        R.update({"bpr_mf": (BPRMF, grid(wd=[1e-5, 1e-4, 1e-3])),
                  "lightgcn": (LightGCN, grid(layers=[2, 3], lr=[1e-3, 5e-3])),
                  "gru4rec": (GRU4Rec, grid(lr=[1e-3, 3e-3], epochs=[400])),
                  "sasrec": (SASRec, grid(lr=[1e-3, 3e-3], epochs=[400]))})
        from recsys.models.lightgcn_ca import CALightGCN
        from recsys.models.sasrec_cl import SASRecCL, SASRecNoCL
        R.update({"lightgcn_ca": (CALightGCN, grid(lr=[5e-3], layers=[2, 3])),
                  "sasrec_cl": (SASRecCL, grid(lr=[3e-3], cl_beta=[0.01, 0.03, 0.1], epochs=[400])),
                  "sasrec_cl_b0": (SASRecNoCL, grid(lr=[1e-3, 3e-3], epochs=[400]))})
    except ImportError:
        pass
    return R


def _row(ds, protocol, stage, name, cfg, variant, S, seed, extra=None):
    r = {"dataset": ds, "protocol": protocol, "stage": stage, "model": name, "variant": variant, "seed": seed,
         "cfg": json.dumps(cfg, sort_keys=True), "n_users": S["n_users"]}
    r.update({m: S.get(m) for m in METRICS})
    r.update(extra or {})
    return r


def _fit_meta(cls, cfg, d, protocol):
    m = cls(**cfg)
    if hasattr(m, "callback"):   # torch model: early stop on the meta target
        m.callback = lambda mod, e: evaluate_arrays(*topk_arrays(mod, d, 20)[:2], d, ks=(10, 20))[0]["NDCG@20"]
    m.fit(d)
    return m


def _merge(path: Path, new_rows: list[dict]):
    """Write rows, replacing earlier rows of the same models (so a partial re-run keeps the other models)."""
    new = pd.DataFrame(new_rows)
    if path.exists() and len(new):
        old = pd.read_csv(path)
        new = pd.concat([old[~old.model.isin(new.model.unique())], new], ignore_index=True)
    new.to_csv(path, index=False)


def run_protocol(ds: str, protocol: str, models: list[str] | None = None, out_dir: Path | None = None, seed: int = 2026):
    R = registry()
    names = models or list(R)
    out_dir = out_dir or ROOT / "results"; out_dir.mkdir(exist_ok=True)
    base = processed(ds) / "splits" / protocol
    variants = ["all", "next"] if protocol == "gts" else ["all"]
    rows, tune = [], []
    for name in names:
        cls, cfgs = R[name]
        best = None
        for cfg in cfgs:
            t = time.time()
            m = _fit_meta(cls, {**cfg, "seed": seed} if "seed" in cls.DEFAULTS else cfg, base / "meta", protocol)
            tp = out_dir.parent / "artifacts/topk" / name / f"{protocol}_meta.parquet"
            tmp = tp.with_name(f"{protocol}_meta.tmp.parquet")       # only the BEST config may become the contract file
            export_topk(m, base / "meta", tmp)
            S, _ = evaluate(tmp, base / "meta")
            be = getattr(m, "best_epoch", None)
            tune.append({"dataset": ds, "protocol": protocol, "model": name, "cfg": json.dumps(cfg, sort_keys=True),
                         "best_epoch": be, "NDCG@20": S["NDCG@20"], "Recall@20": S["Recall@20"], "sec": round(time.time() - t, 1)})
            print(f"[{ds}/{protocol}] meta {name} {cfg} best_epoch={be} NDCG@20={S['NDCG@20']:.4f}", flush=True)
            if best is None or S["NDCG@20"] > best[0]:
                best = (S["NDCG@20"], cfg, be, tp)
                tmp.replace(tp)
            else:
                tmp.unlink()
        _, cfg, be, tp = best
        for v in variants:
            S, _ = evaluate(tp, base / "meta", variant=v)
            rows.append(_row(ds, protocol, "meta", name, cfg, v, S, seed, {"best_epoch": be}))
        vcfg = {**cfg, "seed": seed} if "seed" in cls.DEFAULTS else dict(cfg)
        if be is not None:
            vcfg["epochs"] = int(be)
        m = cls(**vcfg).fit(base / "val")
        vp = out_dir.parent / "artifacts/topk" / name / f"{protocol}_val.parquet"
        export_topk(m, base / "val", vp)
        for v in variants:
            S, _ = evaluate(vp, base / "val", variant=v)
            rows.append(_row(ds, protocol, "val", name, cfg, v, S, seed, {"best_epoch": be}))
            if v == "all":
                print(f"[{ds}/{protocol}] VAL {name} NDCG@20={S['NDCG@20']:.4f} Recall@20={S['Recall@20']:.4f}", flush=True)
        _merge(out_dir / f"baselines_{ds}_{protocol}.csv", rows)
        _merge(out_dir / f"tuning_{ds}_{protocol}.csv", tune)
    return pd.DataFrame(rows), pd.DataFrame(tune)


def refresh_meta(ds: str, protocol: str, models: list[str] | None = None, out_dir: Path | None = None):
    """Rebuild the meta rows and artifacts/topk/{model}/{protocol}_meta.parquet of the SELECTED config (fixed epochs, no
    early stopping, no val/test access).  Needed once because an earlier runner version left the topk file of the last
    grid config (not the best one) in place; the val rows and the tuning table were never affected."""
    out_dir = out_dir or ROOT / "results"
    path = out_dir / f"baselines_{ds}_{protocol}.csv"
    old = pd.read_csv(path)
    sel = old[(old.stage == "val") & (old.variant == "all")]
    R = registry(); base = processed(ds) / "splits" / protocol
    variants = ["all", "next"] if protocol == "gts" else ["all"]
    rows = []
    for r in sel.itertuples():
        if models and r.model not in models:
            continue
        cls = R[r.model][0]; cfg = json.loads(r.cfg)
        c = {**cfg, "seed": int(r.seed)} if "seed" in cls.DEFAULTS else dict(cfg)
        if pd.notna(r.best_epoch):
            c["epochs"] = int(r.best_epoch)
        m = cls(**c).fit(base / "meta")
        tp = out_dir.parent / "artifacts/topk" / r.model / f"{protocol}_meta.parquet"
        export_topk(m, base / "meta", tp)
        for v in variants:
            S, _ = evaluate(tp, base / "meta", variant=v)
            rows.append(_row(ds, protocol, "meta", r.model, cfg, v, S, int(r.seed), {"best_epoch": r.best_epoch}))
        print(f"[{ds}/{protocol}] refreshed meta {r.model}", flush=True)
    keep = old[~((old.stage == "meta") & old.model.isin({x["model"] for x in rows}))]
    pd.concat([keep, pd.DataFrame(rows)], ignore_index=True).to_csv(path, index=False)


def final_test(ds: str, protocol: str, models: list[str] | None = None, seeds=(2026, 2027, 2028, 2029, 2030),
               out_dir: Path | None = None):
    """Run ONCE per project: reads the configs chosen at meta/val from results/baselines_{ds}_{protocol}.csv."""
    out_dir = out_dir or ROOT / "results"
    sel = pd.read_csv(out_dir / f"baselines_{ds}_{protocol}.csv")
    sel = sel[(sel.stage == "val") & (sel.variant == "all")]
    R = registry(); base = processed(ds) / "splits" / protocol
    variants = ["all", "next"] if protocol == "gts" else ["all"]
    rows = []
    for r in sel.itertuples():
        if models and r.model not in models:
            continue
        cls = R[r.model][0]; cfg = json.loads(r.cfg)
        if pd.notna(r.best_epoch):
            cfg["epochs"] = int(r.best_epoch)
        for sd in (seeds if "seed" in cls.DEFAULTS else seeds[:1]):
            m = cls(**({**cfg, "seed": sd} if "seed" in cls.DEFAULTS else cfg)).fit(base / "test")
            tp = out_dir.parent / "artifacts/topk" / r.model / f"{protocol}_test_s{sd}.parquet"
            export_topk(m, base / "test", tp)
            for v in variants:
                S, _ = evaluate(tp, base / "test", variant=v)
                rows.append(_row(ds, protocol, "test", r.model, cfg, v, S, sd))
    df = pd.DataFrame(rows); df.to_csv(out_dir / f"baselines_{ds}_{protocol}_test.csv", index=False)
    return df
