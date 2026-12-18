"""Task 1.6: item_text.parquet + BGE-M3 embeddings + entity centroids.  PYTHONPATH=src python scripts/build_content.py --ds ml-1m"""
import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from recsys.features.text import TEMPLATE_VERSION, build_item_text
from recsys.utils.io import processed

ENC = "BAAI/bge-m3"
TAG = "bge-m3"


def centroids(items, T):
    rows, vecs = [], []
    def add(kind, key, name, idxs, method="item_mean"):
        v = T[idxs].mean(0)
        n = np.linalg.norm(v)
        if n > 0:
            rows.append(dict(entity_type=kind, entity_key=key, display_name=name, n_items=len(idxs),
                             centroid_method=method)); vecs.append(v / n)
    ii = items.item_idx.to_numpy()
    for kind, col_ids, col_names, minn in [("director", "director_ids", "directors", 2), ("actor", "cast_ids", "cast", 2)]:
        d = {}
        for it, ids, names in zip(ii, items[col_ids], items[col_names]):
            for i, n in zip(ids, names):
                d.setdefault(int(i), [n, []])[1].append(it)
        for i, (n, l) in d.items():
            if len(l) >= minn:
                add(kind, f"{kind}:{i}", n, l)
    for kind, col in [("genre", "genres"), ("country", "countries")]:
        d = {}
        for it, vals in zip(ii, items[col]):
            for g in vals:
                if g != "UNK":
                    d.setdefault(g, []).append(it)
        for g, l in d.items():
            add(kind, f"{kind}:{g}", g, l)
    idx = pd.DataFrame(rows)
    idx.insert(0, "entity_row", np.arange(len(idx), dtype="int32"))
    return idx, np.stack(vecs).astype("float32")


def run(ds):
    out = processed(ds)
    items = pd.read_parquet(out / "items.parquet")
    txt = build_item_text(items)
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(ENC, device="cuda")
    model.half(); model.max_seq_length = 512
    tok = model.tokenizer
    txt["n_tokens"] = [len(x) for x in tok(txt.text.tolist(), add_special_tokens=True)["input_ids"]]
    txt.to_parquet(out / "item_text.parquet", index=False)
    emb = model.encode(txt.text.tolist(), batch_size=32, normalize_embeddings=True, show_progress_bar=True,
                       convert_to_numpy=True).astype("float32")
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    T = np.zeros((int(items.item_idx.max()) + 1, emb.shape[1]), dtype="float32")
    T[txt.item_idx.to_numpy()] = emb
    d = out / "embeddings"; d.mkdir(exist_ok=True)
    np.save(d / f"item_content_{TAG}.npy", T)
    meta = dict(encoder=ENC, dim=int(T.shape[1]), max_length=512, normalize=True, pooling="cls(dense)",
                text_template_version=TEMPLATE_VERSION, n_items=len(items), precision="fp16",
                sha256=hashlib.sha256(T.tobytes()).hexdigest())
    (d / f"item_content_{TAG}.meta.json").write_text(json.dumps(meta, indent=1))
    idx, C = centroids(items, T)
    idx.to_parquet(d / "entity_index.parquet", index=False)
    np.save(d / f"entity_centroids_{TAG}.npy", C)
    # lookup for KB1 autocomplete + explanation evidence
    lk = out / "lookup"; lk.mkdir(exist_ok=True)
    vocab = {k: [dict(key=r.entity_key, name=r.display_name, n_items=int(r.n_items)) for r in
                 idx[idx.entity_type == k].sort_values("n_items", ascending=False).itertuples()]
             for k in ["genre", "director", "actor", "country"]}
    vocab["year_range"] = [int(items.year[items.year > 0].min()), int(items.year.max())]
    (lk / "entity_vocab.json").write_text(json.dumps(vocab, ensure_ascii=False))
    ev = items[["item_idx", "title", "year", "genres", "directors", "cast", "countries", "keywords"]].copy()
    ev["overview_short"] = [(o[:300].rsplit(". ", 1)[0] + ".") if len(o) > 300 and ". " in o[:300] else o[:300]
                            for o in items.overview]
    ev.to_parquet(lk / "item_evidence.parquet", index=False)
    print(f"[{ds}] T={T.shape} tokens max={txt.n_tokens.max()} >512: {(txt.n_tokens>512).sum()} "
          f"entities={len(idx)} ({idx.entity_type.value_counts().to_dict()})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--ds", nargs="+", default=["ml-1m", "ml-100k"])
    for d in ap.parse_args().ds:
        run(d)
