# STATUS – cập nhật 2026-12-18

**Giai đoạn hiện tại:** Phase 1 (data pipeline) hoàn tất về mặt tự động; còn 1 việc thủ công (1.4 duyệt mapping). Sẵn sàng bắt đầu Phase 2 sau khi nhóm xác nhận schema freeze.

## Đã xong
- **Phase 0:** dữ liệu thô, `.env`, repo/Makefile/test, EDA (`reports/eda_ml1m.md`).
- **1.1 Parse:** `src/recsys/data/parse_movielens.py` → `data/interim/{ds}/{movies_ml,users_ml,ratings_clean}.parquet`.
- **1.2/1.3 TMDB:** `scripts/build_tmdb.py` (client có cache + retry, Bearer auth). ML-1M: **3,869/3,883 (99.64%)** map với conf ≥0.85 (links 3,827 · imdb_find 11 · search 31 · none 14). ML-100K: 1,647/1,682 (97.92%). Cache JSON ở `data/raw/tmdb/` (122 MB, git-ignore).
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
- 1.4: duyệt tay 21 dòng (ML-1M) + 79 dòng (ML-100K) trong `mapping_review.csv`.
- Chưa có CI workflow; chưa commit git (repo chưa có commit nào). Không commit khi chưa được yêu cầu (CLAUDE.md).
- `overview_vi` đang rỗng (chỉ hiển thị app; fetch ở Phase 6).
- Key TMDB từng xuất hiện trong hội thoại → nên tạo lại key nếu chia sẻ log.

## Tiếp theo (Phase 2)
2.1 `Recommender` base + evaluator full-ranking + metrics (TV1) → 2.2–2.5 baselines song song (TV1/TV2/TV3). Đọc "Quy ước dữ liệu" trong `DECISION.md` (D-009…D-012) trước khi code.
