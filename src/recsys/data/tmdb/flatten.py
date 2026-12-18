"""Task 1.3 – flatten TMDB movie JSON -> one row (plan 2.1.4 / 2.3.2)."""
import pandas as pd

NO_OVERVIEW = ("we don't have an overview", "no overview found")


def flatten(d: dict) -> dict:
    cr = d.get("credits") or {}
    crew = [c for c in cr.get("crew", []) if c.get("job") == "Director"]
    cast = sorted(cr.get("cast", []), key=lambda c: c.get("order", 999))[:5]
    kw = [k["name"] for k in (d.get("keywords") or {}).get("keywords", [])][:20]
    ov = (d.get("overview") or "").strip()
    if ov.lower().startswith(NO_OVERVIEW):
        ov = ""
    rd = d.get("release_date") or ""
    return {
        "tmdb_id": int(d["id"]),
        "tmdb_title": d.get("title") or "", "original_title": d.get("original_title") or "",
        "overview": ov, "overview_vi": "", "tagline": (d.get("tagline") or "").strip(),
        "tmdb_genres": [g["name"] for g in d.get("genres", [])], "keywords": kw,
        "directors": [c["name"] for c in crew], "director_ids": [int(c["id"]) for c in crew],
        "cast": [c["name"] for c in cast], "cast_ids": [int(c["id"]) for c in cast],
        "countries": [c["iso_3166_1"] for c in d.get("production_countries", [])] or ["UNK"],
        "original_language": d.get("original_language") or "",
        "runtime": int(d.get("runtime") or -1),
        "release_date": pd.to_datetime(rd, errors="coerce") if rd else pd.NaT,
        "poster_path": d.get("poster_path"),
        # DISPLAY ONLY – forbidden in models (CLAUDE.md rule 3)
        "display_vote_average": float(d.get("vote_average") or 0),
        "display_vote_count": float(d.get("vote_count") or 0),
        "display_popularity": float(d.get("popularity") or 0),
        "fetched_at": pd.Timestamp.now(tz="UTC"),
    }
