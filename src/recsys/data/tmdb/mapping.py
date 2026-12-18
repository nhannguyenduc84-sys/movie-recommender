"""Task 1.2 – MovieLens -> TMDB mapping (tiers T1..T5), see plan 2.1.3."""
import re
import unicodedata

import pandas as pd
from rapidfuzz import fuzz

ACCEPT_FUZZ, ACCEPT_SCORE, MARGIN, REVIEW_MIN = 85, 0.85, 0.05, 0.6


def norm(s) -> str:
    if not isinstance(s, str):
        return ""
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def tmdb_year(d) -> int:
    rd = (d or {}).get("release_date") or ""
    return int(rd[:4]) if rd[:4].isdigit() else -1


def best_fuzz(ml_titles, tm_titles) -> float:
    a = [norm(t) for t in ml_titles if t]
    b = [norm(t) for t in tm_titles if t]
    return max((fuzz.token_sort_ratio(x, y) for x in a for y in b if x and y), default=0.0)


def ydiff(y_ml: int, y_tm: int) -> int:
    return 99 if y_ml < 0 or y_tm < 0 else abs(y_ml - y_tm)


def validate(row, d: dict, imdb_expected=None):
    """-> (fuzzy, year_diff, imdb_match) for a TMDB detail dict d."""
    f = best_fuzz([row.title_clean, row.title_alt], [d.get("title"), d.get("original_title")])
    yd = ydiff(row.year, tmdb_year(d))
    imdb = (d.get("external_ids") or {}).get("imdb_id")
    im = bool(imdb_expected and imdb and imdb == f"tt{int(imdb_expected):07d}")
    return f, yd, im


def search_score(row, res: dict) -> float:
    f = best_fuzz([row.title_clean, row.title_alt], [res.get("title"), res.get("original_title")])
    return 0.7 * f / 100 + 0.3 * (ydiff(row.year, tmdb_year(res)) <= 1)


def t1_candidates(ds: str, movies: pd.DataFrame, links: pd.DataFrame, latest: pd.DataFrame) -> pd.DataFrame:
    """movie_id -> (imdb_id, tmdb_id_cand). ml-1m: direct join; ml-100k: title+year via ml-latest."""
    links = links.rename(columns={"movieId": "lid", "imdbId": "imdb_id", "tmdbId": "tmdb_cand"})
    if ds == "ml-1m":
        out = movies[["movie_id"]].merge(links, left_on="movie_id", right_on="lid", how="left")
    else:
        from recsys.data.parse_movielens import split_title
        sp = latest.title.map(split_title)
        lat = pd.DataFrame({"lid": latest.movieId, "key": [norm(p[0]) for p in sp],
                            "key_alt": [norm(p[1]) for p in sp], "year": [p[2] for p in sp]})
        k1 = lat.drop_duplicates(["key", "year"]).set_index(["key", "year"]).lid
        k2 = lat[lat.key_alt != ""].drop_duplicates(["key_alt", "year"]).set_index(["key_alt", "year"]).lid
        lid = []
        for r in movies.itertuples():
            v = k1.get((norm(r.title_clean), r.year))
            if v is None and r.title_alt:
                v = k1.get((norm(r.title_alt), r.year)) or k2.get((norm(r.title_alt), r.year))
            if v is None:
                v = k2.get((norm(r.title_clean), r.year))
            lid.append(v)
        out = movies[["movie_id"]].assign(lid=lid).merge(links, on="lid", how="left")
    out["tmdb_cand"] = out.tmdb_cand.astype("Int64")
    out["imdb_id"] = out.imdb_id.astype("Int64")
    return out[["movie_id", "imdb_id", "tmdb_cand"]]
