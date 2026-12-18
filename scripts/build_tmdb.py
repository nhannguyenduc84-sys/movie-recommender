"""Tasks 1.2+1.3: map MovieLens -> TMDB, fetch (cached), flatten.
Usage: PYTHONPATH=src python scripts/build_tmdb.py --ds ml-1m"""
import argparse
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from tqdm import tqdm

from recsys.data.tmdb import mapping as M
from recsys.data.tmdb.client import TMDB
from recsys.data.tmdb.flatten import flatten
from recsys.utils.io import ROOT, interim


def pmap(fn, items, desc, workers=8):
    with ThreadPoolExecutor(workers) as ex:
        return list(tqdm(ex.map(fn, items), total=len(items), desc=desc))


def ok_detail(d):
    return d and not d.get("_not_found") and d.get("id")


def run(ds: str):
    api, out = TMDB(rps=20), interim(ds)
    mv = pd.read_parquet(out / "movies_ml.parquet")
    links = pd.read_csv(ROOT / "data/raw/ml-latest/links.csv")
    latest = pd.read_csv(ROOT / "data/raw/ml-latest/movies.csv")
    cand = M.t1_candidates(ds, mv, links, latest).set_index("movie_id")
    rev_path = out / "mapping_review.csv"
    manual = {}
    if rev_path.exists():
        old = pd.read_csv(rev_path)
        manual = {int(r.movie_id): int(r.tmdb_id_manual) for r in old.itertuples() if pd.notna(r.tmdb_id_manual)}

    res = {}      # movie_id -> dict(tmdb_id, method, conf, fuzzy, yd)
    info = {}     # movie_id -> (cand_id, cand_title, cand_year, score, reason) for review
    rows = {r.movie_id: r for r in mv.itertuples()}

    # --- manual overrides + T1 candidates: fetch details
    first = {m: manual.get(m) or (int(cand.tmdb_cand[m]) if pd.notna(cand.tmdb_cand[m]) else None) for m in rows}
    ids = sorted({v for v in first.values() if v})
    pmap(api.movie, ids, "fetch T1 candidates")
    t1m = "links" if ds == "ml-1m" else "title_year"
    for m, r in rows.items():
        c = first[m]
        if not c:
            continue
        d = api.movie(c)
        if not ok_detail(d):
            continue
        if m in manual:
            res[m] = dict(tmdb_id=c, method="manual", conf=1.0, fuzzy=100.0, yd=M.ydiff(r.year, M.tmdb_year(d)))
            continue
        f, yd, im = M.validate(r, d, cand.imdb_id[m] if pd.notna(cand.imdb_id[m]) else None)
        if f >= M.ACCEPT_FUZZ and yd <= 1:
            res[m] = dict(tmdb_id=c, method=t1m, conf=1.0, fuzzy=f, yd=yd)
        elif im:
            res[m] = dict(tmdb_id=c, method=t1m, conf=0.95, fuzzy=f, yd=yd)
        else:
            info[m] = (c, d.get("title"), M.tmdb_year(d), 0.0, f"T1 failed validation fuzzy={f:.0f} yd={yd}")

    # --- T2: imdb find
    todo = [m for m in rows if m not in res and pd.notna(cand.imdb_id[m])]
    fr = pmap(lambda m: api.find_imdb(cand.imdb_id[m]), todo, "T2 imdb find")
    t2 = {}
    for m, f in zip(todo, fr):
        mr = (f or {}).get("movie_results") or []
        if len(mr) == 1:
            t2[m] = mr[0]["id"]
    pmap(api.movie, sorted(set(t2.values())), "fetch T2")
    for m, c in t2.items():
        d, r = api.movie(c), rows[m]
        if not ok_detail(d):
            continue
        f, yd, _ = M.validate(r, d)
        if yd <= 1 or r.year < 0:
            res[m] = dict(tmdb_id=c, method="imdb_find", conf=0.95, fuzzy=f, yd=yd)

    # --- T3: search
    todo = [m for m in rows if m not in res]

    def search(m):
        r, seen, hits = rows[m], set(), []
        for q in [r.title_clean, r.title_alt]:
            if not q:
                continue
            for yr in ([r.year] if r.year > 0 else []) + [None]:
                s = api.search(f"{ds}_{m}_{M.norm(q)[:40]}_{yr}", q, yr)
                for x in (s or {}).get("results", [])[:5]:
                    if x["id"] not in seen:
                        seen.add(x["id"])
                        hits.append(x)
                if hits:
                    break
        sc = sorted(((M.search_score(r, x), x) for x in hits), key=lambda t: -t[0])
        return sc[:5]

    sr = pmap(search, todo, "T3 search")
    for m, sc in zip(todo, sr):
        if not sc:
            continue
        top, x = sc[0]
        second = sc[1][0] if len(sc) > 1 else 0.0
        info[m] = (x["id"], x.get("title"), M.tmdb_year(x), top, "T3 search")
        if top >= M.ACCEPT_SCORE and top - second >= M.MARGIN:
            res[m] = dict(tmdb_id=x["id"], method="search", conf=round(top, 3), fuzzy=0.0,
                          yd=M.ydiff(rows[m].year, M.tmdb_year(x)))
    pmap(api.movie, sorted({v["tmdb_id"] for v in res.values()}), "fetch final")

    # --- assemble
    dup_ids = {i for i, n in pd.Series([v["tmdb_id"] for v in res.values()]).value_counts().items() if n > 1}
    recs = []
    for m, r in rows.items():
        v = res.get(m)
        imdb = f"tt{int(cand.imdb_id[m]):07d}" if pd.notna(cand.imdb_id[m]) else None
        if v:
            rev = v["tmdb_id"] in dup_ids or (v["method"] == "search" and v["conf"] < 0.95)
            recs.append(dict(movie_id=m, imdb_id=imdb, tmdb_id=v["tmdb_id"], map_method=v["method"],
                             map_confidence=v["conf"], title_fuzzy=v["fuzzy"], year_diff=v["yd"], needs_review=rev))
        else:
            recs.append(dict(movie_id=m, imdb_id=imdb, tmdb_id=None, map_method="none", map_confidence=0.0,
                             title_fuzzy=0.0, year_diff=99, needs_review=m in info))
    mp = pd.DataFrame(recs).astype({"movie_id": "int32", "tmdb_id": "Int32", "map_confidence": "float32",
                                    "title_fuzzy": "float32", "year_diff": "int16"})
    mp.to_parquet(out / "tmdb_mapping.parquet", index=False)

    rv = mp[mp.needs_review | (mp.map_method == "none")].merge(
        mv[["movie_id", "title_raw", "year", "genres_ml"]], on="movie_id"
    )
    rv["genres"] = rv.genres_ml.map(lambda g: "|".join(g) if g is not None else "")
    rv["imdb_url"] = rv.imdb_id.map(lambda x: f"https://www.imdb.com/title/{x}/" if pd.notna(x) and x else "")
    rv["cand_tmdb_id"] = pd.array([info.get(m, (None,) * 5)[0] for m in rv.movie_id], dtype="Int32")
    rv["cand_title"] = [info.get(m, (None,) * 5)[1] for m in rv.movie_id]
    rv["cand_year"] = pd.array([info.get(m, (None,) * 5)[2] for m in rv.movie_id], dtype="Int16")
    rv["cand_score"] = [round(s, 3) if isinstance(s := info.get(m, (None,) * 5)[3], float) else None for m in rv.movie_id]
    rv["cand_tmdb_url"] = rv.cand_tmdb_id.map(lambda x: f"https://www.themoviedb.org/movie/{int(x)}" if pd.notna(x) else "")
    rv["reason"] = [info.get(m, (None,) * 5)[4] or ("duplicate tmdb_id" if m in res else "no candidate") for m in rv.movie_id]
    rv["tmdb_id_manual"] = pd.array([manual.get(m) for m in rv.movie_id], dtype="Int32")
    rv[["movie_id", "title_raw", "year", "genres", "imdb_id", "imdb_url", "map_method", "tmdb_id",
        "cand_tmdb_id", "cand_title", "cand_year", "cand_score", "cand_tmdb_url", "reason", "tmdb_id_manual"]].to_csv(rev_path, index=False)

    flat = pd.DataFrame([flatten(api.movie(int(i))) for i in sorted(mp.tmdb_id.dropna().unique())])
    flat.to_parquet(out / "tmdb_flat.parquet", index=False)

    n = len(mp)
    hi = (mp.map_confidence >= 0.85).sum()
    print(f"\n[{ds}] movies={n}  mapped(conf>=0.85)={hi} ({hi/n:.2%})  none={(mp.map_method=='none').sum()}  "
          f"review_rows={len(rv)}\n{mp.map_method.value_counts().to_string()}")
    print(f"flat rows={len(flat)}  no_overview={(flat.overview=='').sum()}  no_director={(flat.directors.str.len()==0).sum()}  "
          f"no_poster={flat.poster_path.isna().sum()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", default="ml-1m")
    run(ap.parse_args().ds)
