"""python scripts/run_baselines.py --ds ml-1m --protocol loo gts [--models ease sasrec]
Tunes on meta, scores val -> results/baselines_{ds}_{protocol}.csv. Test only with --final-test --i-know-test-runs-once."""
import argparse

from recsys.eval.runner import final_test, refresh_meta, registry, run_protocol

ap = argparse.ArgumentParser()
ap.add_argument("--ds", default="ml-1m")
ap.add_argument("--protocol", nargs="+", default=["loo", "gts"])
ap.add_argument("--models", nargs="+", default=None, choices=list(registry()))
ap.add_argument("--refresh-meta", action="store_true", help="rebuild meta rows/topk of the selected configs (no tuning)")
ap.add_argument("--final-test", action="store_true")
ap.add_argument("--i-know-test-runs-once", action="store_true")
a = ap.parse_args()
for p in a.protocol:
    if a.refresh_meta:
        refresh_meta(a.ds, p, a.models)
    elif a.final_test:
        if not a.i_know_test_runs_once:
            raise SystemExit("test split runs once (CLAUDE.md rule 2): add --i-know-test-runs-once")
        final_test(a.ds, p, a.models)
    else:
        run_protocol(a.ds, p, a.models)
