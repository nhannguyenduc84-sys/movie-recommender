"""TMDB v3 client: Bearer auth (token never in URL), retry/backoff, rate limit, on-disk JSON cache."""
import json
import os
import threading
import time

import requests
from dotenv import load_dotenv

from recsys.utils.io import ROOT

BASE = "https://api.themoviedb.org/3"
CACHE = ROOT / "data/raw/tmdb"


class RateLimiter:
    def __init__(self, rps: float):
        self.gap, self.lock, self.next = 1.0 / rps, threading.Lock(), 0.0

    def wait(self):
        with self.lock:
            now = time.monotonic()
            t = max(now, self.next)
            self.next = t + self.gap
        if t > now:
            time.sleep(t - now)


class TMDB:
    def __init__(self, rps: float = 20):
        load_dotenv(ROOT / ".env")
        tok = os.environ.get("TMDB_READ_ACCESS_TOKEN")
        if not tok:
            raise RuntimeError("TMDB_READ_ACCESS_TOKEN missing in .env")
        self.s = requests.Session()
        self.s.headers.update({"Authorization": f"Bearer {tok}", "accept": "application/json"})
        self.rl = RateLimiter(rps)

    def _get(self, path: str, params: dict | None = None, tries: int = 6):
        for k in range(tries):
            self.rl.wait()
            try:
                r = self.s.get(BASE + path, params=params, timeout=30)
            except requests.RequestException:
                time.sleep(2 ** k)
                continue
            if r.status_code == 200:
                return r.json()
            if r.status_code == 404:
                return {"_not_found": True}
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(float(r.headers.get("Retry-After", 2 ** k)))
                continue
            r.raise_for_status()
        raise RuntimeError(f"TMDB failed after retries: {path}")

    def _cached(self, sub: str, name: str, path: str, params: dict | None = None):
        f = CACHE / sub / f"{name}.json"
        if f.exists():
            return json.loads(f.read_text())
        data = self._get(path, params)
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False))
        tmp.replace(f)
        return data

    def movie(self, tmdb_id: int):
        return self._cached("movie", str(tmdb_id), f"/movie/{tmdb_id}",
                            {"language": "en-US",
                             "append_to_response": "credits,keywords,release_dates,external_ids"})

    def find_imdb(self, imdb_id: int):
        tt = f"tt{int(imdb_id):07d}"
        return self._cached("find", tt, f"/find/{tt}", {"external_source": "imdb_id"})

    def search(self, key: str, query: str, year: int | None):
        p = {"query": query, "include_adult": "false", "language": "en-US"}
        if year and year > 0:
            p["primary_release_year"] = year
        return self._cached("search", key, "/search/movie", p)
