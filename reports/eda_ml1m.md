# EDA ML-1M

(sinh tự động bởi `scripts/eda_ml1m.py`)

- Số dòng: **1,000,209** (gate G1 = 1,000,209) · user: **6,040** · phim có rating: **3,706** / 3,883 trong movies.dat → **177** phim chưa có rating
- Độ thưa: **95.5316%** (theo phim có rating)
- Trùng (user,item): 0
- Thời gian: 2000-04-25 → 2003-02-28

## Phân bố rating

| rating | tỷ lệ |
|---|---|
| 1 | 5.62% |
| 2 | 10.75% |
| 3 | 26.11% |
| 4 | 34.89% |
| 5 | 22.63% |

Positive(≥4) = 57.52% · neutral(3) = 26.11% · negative(≤2) = 16.37%

## Độ dài lịch sử n_u

q0=20 · q10=27 · q25=44 · q50=96 · q75=208 · q90=400 · q100=2314

User có <5 positive (sẽ bị loại): **6**  · <10 positive: 90

## Long-tail (toàn bộ dữ liệu, chỉ để EDA; nhóm thật tính trên fit từng stage)

- Head (20% tương tác đầu): **113** phim (3.0% catalog)
- Tail (20% tương tác cuối): **2524** phim (68.1% catalog)
- Mid: 1069 phim · phim <5 rating: 290 · <20 rating: 663

## Timestamp

- Tỷ lệ rating có ≥1 rating khác của cùng user trong cùng giây: **77.4%** → thứ tự trong chuỗi bị nhân tạo (cần tie-break `movie_id`)
- Khoảng thời gian hoạt động của user: median 0.0 ngày, 62.9% user hoạt động trong <1 ngày
- Tháng đông nhất: 2000-11 (290,793 rating = 29.1%)

## Mốc GTS dự kiến (phân vị 70/80/90 của timestamp)

- q70: 2000-11-22
- q80: 2000-12-02
- q90: 2000-12-29
- **meta**: 55,140 positive · 913 user có target · 380 user warm (≥5 sự kiện trong fit) · item mới (không có trong fit): 0.0% target
- **val**: 57,812 positive · 1,103 user có target · 490 user warm (≥5 sự kiện trong fit) · item mới (không có trong fit): 0.0% target
- **test**: 54,452 positive · 1,188 user có target · 1,154 user warm (≥5 sự kiện trong fit) · item mới (không có trong fit): 0.1% target

## Thể loại

Drama (1603), Comedy (1200), Action (503), Thriller (492), Romance (471), Horror (343), Adventure (283), Sci-Fi (276), Children's (251), Crime (211), War (143), Documentary (127), Musical (114), Mystery (106), Animation (105), Fantasy (68), Western (68), Film-Noir (44)

Phim thiếu năm trong title: 0


## Nhận xét quan trọng cho các phase sau (viết tay)

1. **Phim → TMDB:** `links.csv` (ml-32m) phủ 3,850/3,883 phim ML-1M, có `tmdbId` cho 3,832 (98.7%), không trùng tmdbId. Còn **51 phim** (33 không có trong links + 18 thiếu tmdbId) phải đi qua tầng T2/T3/review tay (task 1.2).
2. **GTS 70/80/90 cho quá ít user warm ở meta/val:** chỉ 380 (meta) và 490 (val) user vừa có target vừa có ≥5 sự kiện trong fit; test 1,154. Nguyên nhân: 62.9% user chấm toàn bộ trong <1 ngày và 29% rating dồn vào 2000-11. Plan đã định ngưỡng 500 user cho fallback → **meta/val chạm ngưỡng**. Cần quyết định ở task 1.7 (xem mục Quyết định cần chốt trong TASKS.md).
3. **Thứ tự chuỗi:** 77.4% rating có rating khác của cùng user trong cùng giây → thứ tự trong chuỗi chủ yếu là nhân tạo; ghi vào hạn chế của báo cáo, giữ tie-break `movie_id`.
4. **Long-tail cực lệch:** 113 phim (3%) chiếm 20% tương tác; 2,524 phim (68%) chiếm 20% cuối. Cách chia Head/Mid/Tail 20/60/20 theo tương tác cho Tail rất lớn theo số phim; nên báo cáo thêm độ nhạy (plan 2.1.7).
5. **Số liệu khác kế hoạch:** độ thưa đo được 95.53% (kế hoạch ghi 95.8%); chỉ 6 user có <5 positive (bị loại).
