# STATUS – cập nhật 2026-12-18

**Giai đoạn hiện tại:** Phase 2 (evaluator + baselines) hoàn tất trên ML-1M (meta/val; **test chưa chạy**). Phase 1 xong, kể cả duyệt tay 1.4 cho `ml-1m`. Bước tiếp: Phase 3 (ba nhánh), sau khi nhóm xác nhận schema freeze.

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

## Tiếp theo (Phase 3)
3.1 CA-LightGCN (TV2), 3.3–3.4 augment + SASRec-CL (TV3), 3.5 nhánh Rocchio (TV2). Đọc D-014/D-015 trong `DECISION.md` trước.
