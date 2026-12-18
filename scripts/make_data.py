"""Run the whole Phase-1 pipeline for one dataset: python scripts/make_data.py --ds ml-1m [--skip-tmdb]"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--ds", default="ml-1m")
ap.add_argument("--skip-tmdb", action="store_true", help="reuse data/interim/{ds}/tmdb_*.parquet")
a = ap.parse_args()
env = {"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"}
steps = [["-m", "recsys.data.parse_movielens", "--ds", a.ds]]
if not a.skip_tmdb:
    steps.append(["scripts/build_tmdb.py", "--ds", a.ds])
steps += [["-m", "recsys.data.build_core", "--ds", a.ds], ["scripts/build_content.py", "--ds", a.ds],
          ["-m", "recsys.data.split", "--ds", a.ds], ["-m", "pytest", "-q", "tests/test_data_gates.py"]]
for s in steps:
    print(">>", " ".join(s), flush=True)
    subprocess.run([sys.executable, *s], cwd=ROOT, env={**env, "HOME": str(Path.home())}, check=True)
