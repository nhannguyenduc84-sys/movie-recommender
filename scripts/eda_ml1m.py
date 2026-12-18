"""EDA ML-1M (task 0.4). Output: reports/eda_ml1m.md + reports/figures/*.png"""
from pathlib import Path
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RAW, FIG = ROOT / "data/raw/ml-1m", ROOT / "reports/figures"
FIG.mkdir(parents=True, exist_ok=True)
rd = lambda f, c: pd.read_csv(RAW / f, sep="::", engine="python", header=None, names=c, encoding="latin-1")
r = rd("ratings.dat", ["user", "item", "rating", "ts"])
m = rd("movies.dat", ["item", "title", "genres"])
r["dt"] = pd.to_datetime(r.ts, unit="s", utc=True)
nU, nI, n = r.user.nunique(), r.item.nunique(), len(r)
L = []; p = L.append
p("# EDA ML-1M\n\n(sinh tự động bởi `scripts/eda_ml1m.py`)\n")
p(f"- Số dòng: **{n:,}** (gate G1 = 1,000,209) · user: **{nU:,}** · phim có rating: **{nI:,}** / {len(m):,} trong movies.dat → **{len(m)-nI}** phim chưa có rating")
p(f"- Độ thưa: **{1-n/(nU*nI):.4%}** (theo phim có rating)")
p(f"- Trùng (user,item): {r.duplicated(['user','item']).sum()}")
p(f"- Thời gian: {r.dt.min():%Y-%m-%d} → {r.dt.max():%Y-%m-%d}\n")

rc = r.rating.value_counts(normalize=True).sort_index()
p("## Phân bố rating\n\n| rating | tỷ lệ |\n|---|---|"); [p(f"| {k} | {v:.2%} |") for k, v in rc.items()]
p(f"\nPositive(≥4) = {rc[[4,5]].sum():.2%} · neutral(3) = {rc[3]:.2%} · negative(≤2) = {rc[[1,2]].sum():.2%}\n")

nu = r.groupby("user").size()
q = nu.quantile([0, .1, .25, .5, .75, .9, 1])
p("## Độ dài lịch sử n_u\n\n" + " · ".join(f"q{int(k*100)}={int(v)}" for k, v in q.items()))
npos = r[r.rating >= 4].groupby("user").size().reindex(nu.index, fill_value=0)
p(f"\nUser có <5 positive (sẽ bị loại): **{(npos<5).sum()}**  · <10 positive: {(npos<10).sum()}\n")

pop = r.groupby("item").size().sort_values(ascending=False)
cum = pop.cumsum() / n
head = (cum <= .2).sum() + 1
tail = (pop[::-1].cumsum()[::-1] / n <= .2).sum()
p("## Long-tail (toàn bộ dữ liệu, chỉ để EDA; nhóm thật tính trên fit từng stage)\n")
p(f"- Head (20% tương tác đầu): **{head}** phim ({head/nI:.1%} catalog)")
p(f"- Tail (20% tương tác cuối): **{tail}** phim ({tail/nI:.1%} catalog)")
p(f"- Mid: {nI-head-tail} phim · phim <5 rating: {(pop<5).sum()} · <20 rating: {(pop<20).sum()}\n")

sg = r.groupby(["user", "ts"]).size()
same = (r.groupby(["user", "ts"]).rating.transform("size") > 1).mean()
p("## Timestamp\n")
p(f"- Tỷ lệ rating có ≥1 rating khác của cùng user trong cùng giây: **{same:.1%}** → thứ tự trong chuỗi bị nhân tạo (cần tie-break `movie_id`)")
span = (r.groupby("user").ts.agg(lambda s: s.max() - s.min()) / 86400)
p(f"- Khoảng thời gian hoạt động của user: median {span.median():.1f} ngày, {(span<1).mean():.1%} user hoạt động trong <1 ngày")
mo = r.set_index("dt").resample("MS").size()
p(f"- Tháng đông nhất: {mo.idxmax():%Y-%m} ({mo.max():,} rating = {mo.max()/n:.1%})\n")

p("## Mốc GTS dự kiến (phân vị 70/80/90 của timestamp)\n")
T = r.ts.quantile([.7, .8, .9]).astype(int)
for k, v in T.items(): p(f"- q{int(k*100)}: {pd.to_datetime(v, unit='s', utc=True):%Y-%m-%d}")
pos = r[r.rating >= 4]
base = set(r[r.ts < T[.7]].user)
for name, lo, hi in [("meta", T[.7], T[.8]), ("val", T[.8], T[.9]), ("test", T[.9], 1 << 62)]:
    w = pos[(pos.ts >= lo) & (pos.ts < hi)]
    fit = r[r.ts < lo].groupby("user").size()
    warm = w[w.user.map(fit).fillna(0) >= 5].user.nunique()
    p(f"- **{name}**: {len(w):,} positive · {w.user.nunique():,} user có target · {warm:,} user warm (≥5 sự kiện trong fit) · item mới (không có trong fit): {(~w.item.isin(set(r[r.ts<lo].item))).mean():.1%} target")

g = m.genres.str.split("|").explode().value_counts()
p("\n## Thể loại\n\n" + ", ".join(f"{k} ({v})" for k, v in g.items()))
m["year"] = m.title.str.extract(r"\((\d{4})\)\s*$")[0].astype(float)
p(f"\nPhim thiếu năm trong title: {m.year.isna().sum()}\n")

open(ROOT / "reports/eda_ml1m.md", "w").write("\n".join(L) + "\n")

fig, ax = plt.subplots(2, 2, figsize=(11, 8))
rc.plot.bar(ax=ax[0, 0], title="Rating"); ax[0, 0].set_xlabel("")
ax[0, 1].hist(nu, bins=60); ax[0, 1].set_xscale("log"); ax[0, 1].set_title("n_u (log x)")
ax[1, 0].loglog(range(1, nI + 1), pop.values); ax[1, 0].set_title("Popularity theo hạng (long-tail)")
mo.plot(ax=ax[1, 1], title="Rating theo tháng")
plt.tight_layout(); plt.savefig(FIG / "eda_ml1m.png", dpi=110)
print("\n".join(L))
