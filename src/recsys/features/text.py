"""Item text template v1 (plan 2.4). Uses only static content fields – no TMDB popularity/votes."""
import hashlib

import pandas as pd

TEMPLATE_VERSION = "v1"


def _uniq(*lists):
    seen, out = set(), []
    for l in lists:
        for x in l:
            if x not in seen:
                seen.add(x)
                out.append(x)
    return out


def build_text(r) -> tuple[str, list[str]]:
    fields, parts = [], []
    yr = f" ({r.year})" if r.year > 0 else ""
    parts.append(f"Title: {r.title}{yr}.")
    fields.append("title")
    g = _uniq(list(r.genres), list(r.tmdb_genres))
    if g:
        parts.append(f"Genres: {', '.join(g)}."); fields.append("genres")
    if len(r.directors):
        parts.append(f"Director: {', '.join(r.directors)}."); fields.append("director")
    if len(r.cast):
        parts.append(f"Cast: {', '.join(r.cast)}."); fields.append("cast")
    c = [x for x in r.countries if x != "UNK"]
    if c:
        parts.append(f"Country: {', '.join(c)}."); fields.append("country")
    if len(r.keywords):
        parts.append(f"Keywords: {', '.join(list(r.keywords)[:10])}."); fields.append("keywords")
    body = r.overview or r.tagline
    if body:
        parts.append(f"Overview: {body}"); fields.append("overview" if r.overview else "tagline")
    return " ".join(parts), fields


def build_item_text(items: pd.DataFrame) -> pd.DataFrame:
    res = [build_text(r) for r in items.itertuples()]
    df = pd.DataFrame({"item_idx": items.item_idx.values, "text": [t for t, _ in res],
                       "text_fields": [f for _, f in res]})
    df["text_sha1"] = df.text.map(lambda s: hashlib.sha1(s.encode()).hexdigest())
    return df
