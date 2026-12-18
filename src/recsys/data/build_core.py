"""Task 1.5 – items / users / interactions (plan 2.1.5, 2.1.6, 2.3.3)."""
import argparse

import numpy as np
import pandas as pd

from recsys.utils.io import interim, load_cfg, processed

LIST_COLS = ["tmdb_genres", "keywords", "directors", "director_ids", "cast", "cast_ids", "countries"]


def build(ds: str):
    cfg, src, out = load_cfg(ds), interim(ds), processed(ds)
    mv = pd.read_parquet(src / "movies_ml.parquet")
    mp = pd.read_parquet(src / "tmdb_mapping.parquet")
    fl = pd.read_parquet(src / "tmdb_flat.parquet")
    r = pd.read_parquet(src / "ratings_clean.parquet")
    us = pd.read_parquet(src / "users_ml.parquet")

    # ---------- interactions ----------
    wmap = {int(k): float(v) for k, v in cfg["label_weights"].items()}
    pos_th, neg_th = cfg["pos_threshold"], cfg["neg_threshold"]
    r["is_pos"] = r.rating >= pos_th
    npos = r.groupby("user_id").is_pos.sum()
    keep = npos[npos >= cfg["min_pos_per_user"]].index
    print(f"[{ds}] users kept {len(keep)}/{r.user_id.nunique()} (dropped {r.user_id.nunique()-len(keep)} with <{cfg['min_pos_per_user']} positives)")
    us = us.assign(n_ratings_total=us.user_id.map(r.groupby("user_id").size()).fillna(0).astype("int32"),
                   n_pos_total=us.user_id.map(npos).fillna(0).astype("int32"))
    us["kept"] = us.user_id.isin(keep)
    users = us[us.kept].sort_values("user_id").reset_index(drop=True)
    users.insert(0, "user_idx", np.arange(len(users), dtype="int32"))

    items = mv.sort_values("movie_id").reset_index(drop=True)
    items.insert(0, "item_idx", np.arange(1, len(items) + 1, dtype="int32"))

    r = r[r.user_id.isin(keep)].copy()
    r["user_idx"] = r.user_id.map(users.set_index("user_id").user_idx).astype("int32")
    r["item_idx"] = r.movie_id.map(items.set_index("movie_id").item_idx).astype("int32")
    # Within the same second the true order is unknown. Tie-break by a deterministic hash of (seed, user, movie), NOT by
    # movie_id: sorting by id would hand sequential models a fake "next id is larger" signal (see DECISION D-014).
    key = (r.user_id.to_numpy("int64") * 1_000_003 + r.movie_id.to_numpy("int64") + int(cfg["seed"]) * 10**12).astype("uint64")
    r["_tie"] = pd.util.hash_array(key)
    r = r.sort_values(["user_idx", "ts", "_tie"]).drop(columns="_tie").reset_index(drop=True)
    r["seq_pos"] = r.groupby("user_idx").cumcount().astype("int32")
    r["label"] = np.where(r.rating >= pos_th, "pos", np.where(r.rating <= neg_th, "neg", "neutral"))
    r["y"] = np.where(r.label == "pos", 1, np.where(r.label == "neg", 0, -1)).astype("int8")
    r["w"] = r.rating.map(wmap).fillna(0.0).astype("float32")
    r["gain"] = np.where(r.rating == 5, 2, np.where(r.rating == 4, 1, 0)).astype("int8")
    posrank = r[r.label == "pos"].groupby("user_idx").cumcount(ascending=False) + 1
    r["pos_rank_from_end"] = pd.array(posrank.reindex(r.index), dtype="Int32")
    inter = r[["user_idx", "item_idx", "rating", "ts", "seq_pos", "label", "y", "w", "gain",
               "pos_rank_from_end"]].copy()
    inter["label"] = inter.label.astype("category")

    # ---------- items ----------
    it = items.merge(mp[["movie_id", "tmdb_id", "map_method", "map_confidence"]], on="movie_id", how="left")
    ok = it.map_confidence.fillna(0) >= 0.85
    it.loc[~ok, "tmdb_id"] = pd.NA
    it = it.merge(fl.drop(columns=["fetched_at"]), on="tmdb_id", how="left")
    it["has_tmdb"] = it.tmdb_title.notna()
    it["meta_source"] = np.where(it.has_tmdb, "tmdb", "ml_only")
    for c in LIST_COLS:
        it[c] = it[c].map(lambda v: list(v) if v is not None and not (isinstance(v, float)) else [])
    for c in ["overview", "overview_vi", "tagline", "original_language"]:
        it[c] = it[c].fillna("")
    it["runtime"] = it.runtime.fillna(-1).astype("int16")
    ry = it.release_date.dt.year.fillna(-1).astype(int)
    it["year"] = np.where(it.year < 0, ry, it.year).astype("int16")
    it["title"] = it.title_clean
    it["has_overview"] = it.overview != ""
    it["has_director"] = it.directors.map(len) > 0
    it["has_cast"] = it.cast.map(lambda v: len(v) > 0)
    it["has_poster"] = it.poster_path.notna()
    allg = sorted({g for gs in it.genres_ml for g in gs})
    gbit = {g: 1 << i for i, g in enumerate(allg)}
    it["genres"] = it.genres_ml
    it["genre_mask"] = it.genres.map(lambda gs: sum(gbit[g] for g in gs)).astype("int32")
    cnt = inter.groupby("item_idx").size()
    it["n_ratings_total"] = it.item_idx.map(cnt).fillna(0).astype("int32")   # EDA only!
    it["in_eval_catalog"] = it.n_ratings_total > 0
    it["tmdb_id"] = it.tmdb_id.astype("Int32")
    cols = ["item_idx", "movie_id", "tmdb_id", "title", "year", "genres", "genre_mask", "tmdb_genres", "keywords",
            "directors", "director_ids", "cast", "cast_ids", "countries", "original_language", "runtime",
            "overview", "overview_vi", "tagline", "poster_path", "display_vote_average", "display_vote_count",
            "display_popularity", "has_tmdb", "has_overview", "has_director", "has_cast", "has_poster",
            "meta_source", "in_eval_catalog", "n_ratings_total"]
    it = it[cols]

    it.to_parquet(out / "items.parquet", index=False)
    users.to_parquet(out / "users.parquet", index=False)
    inter.to_parquet(out / "interactions.parquet", index=False)
    (out / "genres.txt").write_text("\n".join(allg))
    print(f"[{ds}] items={len(it)} (in_eval_catalog={it.in_eval_catalog.sum()}, ml_only={(~it.has_tmdb).sum()}, "
          f"no_overview={(~it.has_overview).sum()}) interactions={len(inter)} labels={inter.label.value_counts().to_dict()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", nargs="+", default=["ml-1m", "ml-100k"])
    for d in ap.parse_args().ds:
        build(d)
