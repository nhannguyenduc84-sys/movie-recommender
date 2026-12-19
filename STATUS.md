# STATUS – cập nhật 2026-12-19

**Giai đoạn hiện tại:** Phase 3 (ba nhánh) cài đặt và chạy xong trên ML-1M: 3.1–3.7 ✅ (3.5 đóng theo tiêu chí mới D-018). **Test split chưa chạy.** **Schema freeze (1.10) và feature freeze (3.8) đã chốt 2026-12-19 (D-021)**, cùng D-018/D-019/D-020. **Phase 4.1 (candidate union) xong** (D-022, chưa commit); bước tiếp: 4.2 feature builder.

## Đã xong
- **Phase 0:** dữ liệu thô, `.env`, repo/Makefile/test, EDA (`reports/eda_ml1m.md`).
- **1.1 Parse:** `src/recsys/data/parse_movielens.py` → `data/interim/{ds}/{movies_ml,users_ml,ratings_clean}.parquet`.
- **1.2/1.3/1.4 TMDB:** `scripts/build_tmdb.py` (client có cache + retry, Bearer auth, đã áp dụng `tmdb_id_manual` từ `mapping_review.csv`). ML-1M: **3,875/3,883 (99.79%)** map với conf ≥0.85 (links 3,826 · imdb_find 11 · search 30 · manual 8 · none 8). ML-100K: 1,647/1,682 (97.92%). Cache JSON ở `data/raw/tmdb/` (122 MB, git-ignore).
- **1.5 Core:** `build_core.py` → `items/users/interactions.parquet`. ML-1M: 6,034/6,040 user giữ (loại 6), 999,943 tương tác (pos 575,272 · neutral 261,160 · neg 163,511), 3,883 item (3,705 trong eval catalog).
- **1.6 Content:** `scripts/build_content.py` → `item_text`, `item_content_bge-m3.npy` (3884×1024, fp16 encode, chuẩn L2), `entity_index/centroids` (3,853 thực thể), `entity_vocab.json`, `item_evidence.parquet`. Token tối đa 319 (<512).
- **1.7–1.9 Splits/stats/seq:** `recsys.data.split` → `splits/{gts,loo,cold}/…` (fit, target, exclude, item/user_stats, graph_edges, seq_train/eval, item_neighbors, manifest) cho cả hai dataset. Chạy lại cho ra file giống hệt (sha256 trùng).
- **1.10 Gates:** `tests/test_data_gates.py` – 26 test pass (G2–G10 + nested-fit + seq). Đã kiểm chứng bằng *negative control* (chèn 1 dòng tương lai vào fit → test fail).
- Lint ruff sạch; `make data DS=ml-1m` chạy cả pipeline.

## Số liệu split ML-1M
| Protocol | Stage | #target user (warm) | #target | Ghi chú |
|---|---|---|---|---|
| GTS 70/80/90 | meta / val / test | 378 / 490 / 1,156 | 55k / 58k / 54k | natural_cold: 529 / 613 / 27 |
| LOO-3 | meta / val / test | 6,034 mỗi stage | 6,034 | |
| Cold | test | item: 4,758 user × 370 cold item (57,550 target) | cold user: 604 user, 603 có target (11,088) | val_warm 543 user |

## Việc còn mở
- 1.4: đã xong `ml-1m` (còn 8 phim `none` giữ ở dạng `ml_only`); `ml-100k` (79 dòng) không bắt buộc vì chỉ dùng để debug/smoke test.
- CI (`.github/workflows/ci.yml`) + `uv.lock` đã thêm, đã mô phỏng cục bộ không có dữ liệu (ruff sạch, test skip), nhưng chưa chạy trên GitHub. Sau khi đổi dependency chạy `make lock` và commit `uv.lock`.
- `src/recsys/data/loaders.py` sẽ viết ở đầu Phase 2 (torch đã có trong `.venv`).
- Tài liệu dữ liệu: `docs/data.md`.
- `overview_vi` đang rỗng (chỉ hiển thị app; fetch ở Phase 6).
- Key TMDB từng xuất hiện trong hội thoại → nên tạo lại key nếu chia sẻ log.

## Phase 2 – kết quả (ML-1M, val, user warm, full-ranking, seed 2026)
Chi tiết: `results/baselines_summary.md`; log tuning: `results/tuning_*.csv`. Cách chạy: `make baselines`.

| Model | LOO NDCG@20 | LOO Recall@20 | GTS NDCG@20 (val, 490 user) |
|---|---|---|---|
| SASRec | 0.1998 | 0.4218 | 0.1244 |
| GRU4Rec | 0.1993 | 0.4246 | 0.1145 |
| EASE | 0.0879 | 0.2131 | 0.1455 |
| LightGCN (ID) | 0.0706 | 0.1772 | **0.1475** |
| BPR-MF | 0.0692 | 0.1710 | 0.1412 |
| ItemKNN | 0.0686 | 0.1707 | 0.1383 |
| MostPop | 0.0356 | 0.0930 | 0.1216 |
| TF-IDF-KNN / BGE-KNN | 0.0251 / 0.0144 | 0.0585 / 0.0376 | 0.0363 / 0.0314 |
| RecentPop / Random | 0.0196 / 0.0020 | 0.0517 / 0.0065 | 0.1204 / 0.0079 |

Nhận xét (chỉ là quan sát trên 1 seed, chưa có kiểm định):
- **LOO:** mô hình tuần tự (SASRec, GRU4Rec) gấp ~2,3 lần EASE. Một phần do người dùng chấm theo từng loạt: Recall@20 khi target cùng giây với sự kiện cuối là 0,55 (GRU4Rec) so với 0,33 khác giây; nhưng ngay cả khác giây vẫn cao hơn EASE (0,19). Cả hai model chạm hoặc gần trần epoch cũ, đã nâng lên 400.
- **GTS:** mọi model CF và MostPop nằm sát nhau; chênh lệch trong khoảng nhiễu (chỉ 378/490 user warm). RecentPop không hơn MostPop trên ML-1M. Mô hình tuần tự *kém* hơn CF trên GTS vì cửa sổ target dài, không phải "next item".
- **Long-tail:** MostPop/EASE gần như không gợi ý được phim đuôi (Recall@20 tail ≈ 0–0,01 trên LOO); SASRec/GRU4Rec 0,18–0,19, LightGCN 0,04. Đây là chỗ nhánh nội dung (Phase 3) có thể thắng.
- Content-only (TF-IDF, BGE) yếu hơn MostPop về NDCG nhưng Coverage cao; chỉ có ý nghĩa làm đặc trưng/cold-start.

Lưu ý quan trọng: **D-014** – phát hiện và sửa lỗi thứ tự trong cùng giây (sắp theo `movie_id` làm lộ tín hiệu giả cho model tuần tự). Dữ liệu đã build lại; kết quả cũ trước D-014 vô hiệu.

## Việc còn mở của Phase 2
- ItemKNN chọn k nhỏ nhất của lưới (20) → có thể thử k=10. Chưa đối chiếu SASRec/LightGCN với RecBole.
- Bảng test (5 seed) chưa chạy, sẽ chạy ở Phase 6 qua `--final-test --i-know-test-runs-once`.
- Khoảng tin cậy bootstrap và Wilcoxon chưa làm (Phase 6.3); với GTS chỉ 378/490 user nên kết luận về thứ hạng model chưa chắc chắn.
- Chưa đánh giá cold-item/cold-user cho Random/Content-KNN (thuộc 3.2/3.6).

## Phase 3 – kết quả (ML-1M, user warm, 1 seed 2026; chi tiết `results/baselines_summary.md`, `results/cold_*.csv`)
| Nhánh | LOO val NDCG@20 | GTS val NDCG@20 | So với baseline tương ứng |
|---|---|---|---|
| N1 CA-LightGCN | 0.0713 | 0.1366 | LightGCN 0.0706 / 0.1475 |
| N2 SASRec-CL (β=0,01) | 0.2070 | 0.1186 | SASRec 0.1998 / 0.1244; không-CL (A5) 0.2030 / 0.1080 |
| N3 Content-Rocchio (warm, λ=0,8) | 0.0401 | 0.1205 | MostPop 0.0356 / 0.1216 |

- **Cold-item (KB4, 4.758 user, xếp hạng trong 370 phim cold):** CA-LightGCN Recall@20 **0,287** / NDCG@20 0,244; BGE-KNN 0,281 / 0,217; ngẫu nhiên 0,062; LightGCN-ID 0,047; MostPop 0,033. Ablation A1 (bỏ content) = MostPop (0,033), A2 (bỏ ID-dropout) 0,190. Chế độ `mixed` (cold chen vào phim chưa xem): mọi model ≈ 0 (BGE-KNN 0,070 là cao nhất) → phim mới chưa tự chen được vào top-20 nếu không có cơ chế ép/boost ở fusion.
- **Cold-user (KB1, 603 user, NDCG@20):** n_obs=0: Genre-Pop 0,155 > MostPop 0,149 > Rocchio(λ=0,8) 0,124; Rocchio theo plan (λ=0,05) chỉ 0,031. n_obs=1/3/5: Rocchio 0,124–0,128, vẫn thấp hơn MostPop. Lịch sử ngắn chưa giúp (popularity chi phối). Khai báo thể loại suy từ hành vi thật nên số này lạc quan.
- **Đa dạng (GTS val):** CA-LightGCN Coverage@10 0,216 và Recall@20 mid 0,103 so với LightGCN 0,063 / 0,040 với NDCG ngang nhau; SASRec-CL cũng tăng mid/tail so với SASRec. Trên LOO thì tail của CA-LightGCN thấp hơn LightGCN (0,025 vs 0,042).

**Cảnh báo/giới hạn Phase 3**
- Tiêu chí 3.5 "vượt Genre-Pop ở n_obs=0" **không đạt**; nội dung chủ yếu giúp cold-item và làm feature cho Phase 4, không giúp cold-user hơn pop-theo-thể-loại trên ML-1M.
- **Tái lập trên cold-dev (D-018):** n_obs=0 MostPop 0,151 · Genre-Pop 0,149 · Rocchio 0,137; không cấu hình nào trong lưới 260 vượt MostPop (cấu hình sát nhất chỉ ngang vì w≈0). Tăng w đổi NDCG lấy Coverage@10 (0,004 → ~0,25, NDCG ≈ 0,06–0,07 ở n_obs≥1).
- **D-020:** mặc định `recommend_cold` đổi `lam_pop` 0,05 → 0,8 (`PRODUCT_LAM_POP`); với 0,05 KB1 gần ngẫu nhiên (NDCG ≈ 0,03). Có test.
- Đích cold mang tính test (train một lần). CA-LightGCN v2 (`cold_sim`) được sửa *sau khi* thấy v1 (0,068 ≈ ngẫu nhiên); xem D-017, số v1 giữ ở `results/cold_item_ml-1m_v1_as_planned.csv`.
- Loss CL β=0,1 (theo plan) làm giảm NDCG; β=0,01 hơn SASRec 0,007 trên LOO val (1 seed, chưa kiểm định → coi là ngang). GTS kém SASRec nhẹ, trong nhiễu (490 user).
- Rocchio trên GTS chọn λ=3,2 (biên lưới) → thực chất ≈ MostPop.
- D-016: lỗi cũ của runner Phase 2 (file topk meta) đã sửa; các dòng meta đã dựng lại, val không đổi.

## Việc còn mở của Phase 3
- 3.5 đã đóng theo tiêu chí mới (D-018 Accepted); tiêu chí (iii) đóng góp ở fusion kiểm ở Phase 4. Tập cold-dev độc lập đã có (`splits/cold_dev`, `scripts/tune_cold_dev.py`).
- Gate `e_u` (LSTUR, A8): không làm (D-021), A8 = N/A.
- Rocchio trên GTS chọn λ=3,2 ở biên lưới (≈ MostPop): mở rộng lưới hoặc ghi rõ trong báo cáo.
- Độ bền 5 seed trên val đã có (D-019, Accepted): nhánh content/CL không thắng rõ về NDCG; giá trị ở độ ổn định (LOO) và độ phủ/đuôi (GTS).
- 3.8 đã freeze (D-021); `artifacts/scores/*_cand.parquet` làm ở 4.1.
- Nhiều seed + kiểm định (6.3) vẫn chưa có.

## Phase 4.1 – Candidate union & candidate recall (ML-1M, user warm, 1 seed; D-022)
Hợp top-100 của 3 nhánh (cấu hình đóng băng D-021, refit theo stage); chi tiết `results/candidate_recall_ml-1m_{gts,loo}.csv`. Chỉ đo trên meta/val; stage test chỉ dựng file, không đo.

| Nguồn (M=100) | GTS val recall | GTS val tail | LOO val recall | LOO val tail |
|---|---|---|---|---|
| **Union** | **0,533** (hit-rate 0,882) | 0,115 | **0,803** | 0,493 |
| CA-LightGCN | 0,338 | 0,065 | 0,448 | 0,113 |
| SASRec-CL | 0,296 | 0,058 | 0,718 | 0,466 |
| Content-Rocchio | 0,289 | 0,000 | 0,293 | 0,000 |

- **Kích thước:** LOO ~223 ứng viên/user (đúng ước lượng plan); GTS warm ~344 (user warm có lịch sử dài, ít trùng giữa các nhánh); trung bình mọi user GTS ~150 vì user `natural_cold` rơi về MostPop ở cả 3 nhánh (cùng 100 ứng viên, `n_src`=3).
- **Union hơn nhánh tốt nhất:** +0,195 trên GTS val (0,533 vs 0,338), +0,085 trên LOO (0,803 vs 0,718). Trần `oracle_Recall@20` của reranker: GTS val 0,652, LOO 0,803 (so với Recall@20 baseline tốt nhất ≈ 0,17 / 0,42) → còn nhiều chỗ để fusion cải thiện, nhưng đó là trần, không phải kỳ vọng.
- **Đánh đổi M:** recall chưa bão hòa (GTS val: M=20/50/100 → 0,250/0,395/0,533 với 75/180/344 ứng viên; LOO 0,526/0,693/0,803 với 51/120/223). K_cand chốt ở 4.3 trên val.
- **Tái lập:** refit khớp topk đóng băng 100% user (GTS); LOO lệch 0,03–0,1% user ở 1 item sát hạng 100 (GPU không bit-exact). Chưa phải lỗi, ghi ở D-022.
- Nhánh nội dung chủ yếu đóng góp phim head (recall head ≈ 0,98 ở GTS), không có phim tail: đúng kết luận D-018/D-019, kiểm đóng góp thật ở fusion (A10/A14).

## Tiếp theo
Phase 4: 4.2 feature builder (đã có `candidates_{stage}.parquet` + `_cand.parquet`), 4.3 LightGBM LambdaRank.
