"""Task 1.1 – parse + clean MovieLens (ml-1m, ml-100k) -> data/interim/{ds}/*.parquet"""
import argparse
import re

import numpy as np
import pandas as pd

from recsys.utils.io import ROOT, interim

ARTICLES = r"(The|A|An|Les|La|Le|L'|Il|Lo|Das|Der|Die|El|Los|Las|Un|Une|Des|De|Het|Det|Den)"
RE_ART = re.compile(rf"^(.*), {ARTICLES}$")
RE_YEAR = re.compile(r"\s*\((\d{4})\)\s*$")
RE_PAREN = re.compile(r"^(.*?)\s*\(([^()]*)\)$")


def fix_article(s: str) -> str:
    m = RE_ART.match(s.strip())
    if not m:
        return s.strip()
    art = m.group(2)
    return f"{art}{m.group(1)}" if art.endswith("'") else f"{art} {m.group(1)}"


def split_title(raw: str):
    """-> (title_clean, title_alt, year). Alt = trailing parenthesised aka, if any."""
    t = raw.strip()
    ym = RE_YEAR.search(t)
    year = int(ym.group(1)) if ym else -1
    if ym:
        t = t[: ym.start()]
    alt = None
    pm = RE_PAREN.match(t)
    if pm and pm.group(1).strip():
        t, alt = pm.group(1), pm.group(2)
        alt = re.sub(r"^a\.k\.a\.\s*", "", alt.strip(), flags=re.IGNORECASE)
        alt = fix_article(alt) or None
    return fix_article(t), alt, year


def parse_ml1m(raw):
    rd = lambda f, c: pd.read_csv(raw / f, sep="::", engine="python", header=None, names=c,
                                  encoding="latin-1")
    r = rd("ratings.dat", ["user_id", "movie_id", "rating", "ts"])
    m = rd("movies.dat", ["movie_id", "title_raw", "genres"])
    u = rd("users.dat", ["user_id", "gender", "age_group", "occupation", "zip"])
    m["genres_ml"] = m.pop("genres").str.split("|")
    return r, m, u


def parse_ml100k(raw):
    r = pd.read_csv(raw / "u.data", sep="\t", header=None, names=["user_id", "movie_id", "rating", "ts"])
    genres = pd.read_csv(raw / "u.genre", sep="|", header=None, names=["g", "i"], encoding="latin-1")
    gnames = genres.sort_values("i").g.tolist()
    cols = ["movie_id", "title_raw", "release_date", "video_date", "url"] + gnames
    m = pd.read_csv(raw / "u.item", sep="|", header=None, names=cols, encoding="latin-1")
    flags = m[gnames].to_numpy()
    m["genres_ml"] = [[g for g, f in zip(gnames, row) if f and g != "unknown"] for row in flags]
    m["title_raw"] = m.title_raw.str.strip()
    m = m[["movie_id", "title_raw", "genres_ml"]]
    occ = pd.read_csv(raw / "u.occupation", header=None)[0].tolist()
    u = pd.read_csv(raw / "u.user", sep="|", header=None, names=["user_id", "age", "gender", "occ", "zip"])
    u["occupation"] = u.occ.map({o: i for i, o in enumerate(occ)}).astype("int8")
    u["age_group"] = pd.cut(u.age, [0, 17, 24, 34, 44, 49, 55, 200], labels=[1, 18, 25, 35, 45, 50, 56]).astype(int)
    return r, m, u[["user_id", "gender", "age_group", "occupation", "zip"]]


def run(ds: str):
    raw = ROOT / "data/raw" / ds
    r, m, u = (parse_ml1m if ds == "ml-1m" else parse_ml100k)(raw)
    out = interim(ds)

    parts = m.title_raw.map(split_title)
    m["title_clean"] = [p[0] for p in parts]
    m["title_alt"] = [p[1] for p in parts]
    m["year"] = np.array([p[2] for p in parts], dtype="int16")
    for c in ("title_raw", "title_clean"):
        m[c] = m[c].str.normalize("NFC")
    m = m[["movie_id", "title_raw", "title_clean", "title_alt", "year", "genres_ml"]].astype({"movie_id": "int32"})

    n0 = len(r)
    r = r.sort_values(["user_id", "movie_id", "ts"]).drop_duplicates(["user_id", "movie_id"], keep="last")
    dup = n0 - len(r)
    assert r.rating.between(1, 5).all() and (r.ts > 0).all()
    assert r.movie_id.isin(m.movie_id).all(), "rating refers to unknown movie"
    r["same_ts_group"] = r.groupby(["user_id", "ts"]).movie_id.transform("size").astype("int16")
    r = r.astype({"user_id": "int32", "movie_id": "int32", "rating": "int8", "ts": "int64"})
    r = r.sort_values(["user_id", "ts", "movie_id"]).reset_index(drop=True)

    u = u.astype({"user_id": "int32", "age_group": "int8", "occupation": "int8"})
    u["zip"] = u["zip"].astype(str)
    m.to_parquet(out / "movies_ml.parquet", index=False)
    u.to_parquet(out / "users_ml.parquet", index=False)
    r.to_parquet(out / "ratings_clean.parquet", index=False)
    print(f"[{ds}] movies={len(m)} users={len(u)} ratings={len(r)} dup_removed={dup} "
          f"alt_titles={m.title_alt.notna().sum()} year_missing={(m.year < 0).sum()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", nargs="+", default=["ml-1m", "ml-100k"])
    for d in ap.parse_args().ds:
        run(d)
