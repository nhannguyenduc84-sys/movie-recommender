"""Build results/baselines_summary.md from results/baselines_{ds}_{protocol}.csv (meta = tuning stage, val = selection)."""
import sys
from pathlib import Path

import pandas as pd

def md(df: pd.DataFrame) -> str:
    cols = ["model"] + list(df.columns)
    rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for k, r in df.iterrows():
        rows.append("| " + " | ".join([str(k)] + ["" if pd.isna(x) else (f"{x:.4f}" if isinstance(x, float) and abs(x) < 10 else f"{x:g}") for x in r]) + " |")
    return "\n".join(rows)


ds = sys.argv[1] if len(sys.argv) > 1 else "ml-1m"
R = Path(__file__).resolve().parents[1] / "results"
out = [f"# Baselines ({ds}) – tune trên meta, chọn trên val. Chỉ user warm, full-ranking, 1 seed (2026).\n",
       "Test **chưa chạy** (CLAUDE.md rule 2). Cột `ep` = số epoch tốt nhất trên meta (model torch).\n"]
for p in ["loo", "gts"]:
    f = R / f"baselines_{ds}_{p}.csv"
    if not f.exists():
        continue
    d = pd.read_csv(f); a = d[d.variant == "all"]
    n = a.groupby("stage").n_users.first().to_dict()
    out.append(f"\n## {p.upper()} – #user warm: meta {n.get('meta')}, val {n.get('val')}\n")
    v, m = a[a.stage == "val"].set_index("model"), a[a.stage == "meta"].set_index("model")
    t = pd.DataFrame({"NDCG@20 val": v["NDCG@20"], "Recall@20 val": v["Recall@20"], "NDCG@10 val": v["NDCG@10"],
                      "MRR@10 val": v["MRR@10"], "R@20 head": v["Recall@20_head"], "R@20 mid": v["Recall@20_mid"],
                      "R@20 tail": v["Recall@20_tail"], "Cov@10": v["Coverage@10"], "APLT@10": v["APLT@10"],
                      "NDCG@20 meta": m["NDCG@20"], "ep": v["best_epoch"]}).sort_values("NDCG@20 val", ascending=False)
    out.append(md(t))
    if p == "gts":
        nx = d[(d.variant == "next") & (d.stage == "val")].set_index("model")
        out.append("\nGTS-next (chỉ mục tiêu đầu tiên của mỗi user trong cửa sổ), val:\n")
        out.append(md(nx[["NDCG@10", "Recall@10", "MRR@10"]].sort_values("NDCG@10", ascending=False)))
(R / "baselines_summary.md").write_text("\n".join(out) + "\n")
print("\n".join(out))
