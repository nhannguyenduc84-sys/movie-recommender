# TRACKING

Trạng thái: ☐ chưa · ◐ đang làm · ✅ xong · ⛔ bị chặn. Chi tiết "Xong khi" xem `TASKS.md`. Cập nhật bảng này khi đổi trạng thái.

## Tiến độ theo task
| Task | Việc | Người | Trạng thái | Ghi chú |
|---|---|---|---|---|
| 0.1 | Tải dữ liệu thô | TV1 | ✅ | md5 khớp |
| 0.2 | TMDB key + `.env` | TV2 | ✅ | v3 và v4 đều 200 |
| 0.3 | Repo, Makefile, test | TV1 | ✅ | ruff; CI `.github/workflows/ci.yml` (ruff + pytest, `uv sync --frozen`) và `uv.lock`, `.python-version` 3.10 đã có (chưa chạy trên GitHub) |
| 0.4 | EDA ML-1M | TV3 | ✅ | `reports/eda_ml1m.md` |
| 0.5 | Config chung | ALL | ✅ | `configs/data/*.yaml` |
| 1.1 | Parse MovieLens | TV1 | ✅ | ml-1m + ml-100k |
| 1.2 | Mapping TMDB | TV2 | ✅ | ML-1M 99.64% · ML-100K 97.92% |
| 1.3 | Fetch + flatten TMDB | TV2 | ✅ | 3,866 + 1,628 phim; cache data/raw/tmdb |
| 1.4 | Review tay mapping | TV1+TV2 | ◐ | 21 dòng ML-1M + 79 ML-100K trong mapping_review.csv; cần người duyệt |
| 1.5 | items/users/interactions | TV1 | ✅ | 6,034 user, 999,943 tương tác |
| 1.6 | Embedding BGE-M3 | TV2 | ✅ | 1024-d, 3,853 entity centroid |
| 1.7 | Split GTS/LOO/cold | TV1 | ✅ | GTS/LOO-3/cold; D-006 đã chốt |
| 1.8 | Thống kê theo stage | TV1 | ✅ | item/user stats, graph, cooc, neighbors |
| 1.9 | seq_train/seq_eval | TV3 | ✅ | left-pad, max_len 200 (ML-1M) / 50 (ML-100K) |
| 1.10 | Test rò rỉ + freeze schema | TV1 | ✅ | 26 test pass + negative control; chờ nhóm xác nhận freeze |
| 2.1 | Recommender + export_topk + evaluator | TV1 | ✅ | `tests/test_eval_metrics.py` (ví dụ tính tay) |
| 2.2–2.5 | Heuristic, ItemKNN, EASE, BPR-MF, LightGCN, GRU4Rec, SASRec, TF-IDF/BGE-KNN | TV1–3 | ✅ | `src/recsys/models/`; chưa đối chiếu RecBole |
| 2.6 | Bảng baseline | TV1 | ✅ | `results/baselines_summary.md` (meta/val; test chưa chạy) |
| 3–6 | 3 nhánh, fusion, LLM, ablation, demo | – | ☐ | xem `TASKS.md` |

## Mốc
| Mốc | Mục tiêu | Trạng thái |
|---|---|---|
| Schema freeze | cuối tuần 3 | ◐ (code + test xong, chờ nhóm xác nhận) |
| Feature freeze các nhánh | cuối tuần 8 | ☐ |
| Chạy test một lần | tuần 12 | ☐ |

## Nhật ký thí nghiệm
Mỗi lần chạy ghi một dòng. `exp_id` khớp `artifacts/metrics/{exp_id}/`. Chỉ stage `test` mới được ghi vào cột "Test".

| exp_id | Ngày | Model | Protocol/Stage | Config hash | Seed | NDCG@20 | Recall@20 | Test? | Ghi chú |
|---|---|---|---|---|---|---|---|---|---|
| p2_loo_val_sasrec | 2026-12-18 | sasrec | loo/val | cb26d7 | 2026 | 0.1998 | 0.4218 | không | tune trên meta (D-015) |
| p2_loo_val_gru4rec | 2026-12-18 | gru4rec | loo/val | cb26d7 | 2026 | 0.1993 | 0.4246 | không | tune trên meta (D-015) |
| p2_loo_val_ease | 2026-12-18 | ease | loo/val | eaed9c | 2026 | 0.0879 | 0.2131 | không | tune trên meta (D-015) |
| p2_loo_val_lightgcn | 2026-12-18 | lightgcn | loo/val | 64cf2e | 2026 | 0.0706 | 0.1772 | không | tune trên meta (D-015) |
| p2_loo_val_bpr_mf | 2026-12-18 | bpr_mf | loo/val | 06cc81 | 2026 | 0.0692 | 0.1710 | không | tune trên meta (D-015) |
| p2_loo_val_itemknn | 2026-12-18 | itemknn | loo/val | 985cde | 2026 | 0.0686 | 0.1707 | không | tune trên meta (D-015) |
| p2_loo_val_mostpop | 2026-12-18 | mostpop | loo/val | bf21a9 | 2026 | 0.0356 | 0.0930 | không | tune trên meta (D-015) |
| p2_loo_val_tfidf_knn | 2026-12-18 | tfidf_knn | loo/val | bf21a9 | 2026 | 0.0251 | 0.0585 | không | tune trên meta (D-015) |
| p2_loo_val_recentpop | 2026-12-18 | recentpop | loo/val | bf21a9 | 2026 | 0.0196 | 0.0517 | không | tune trên meta (D-015) |
| p2_loo_val_bge_knn | 2026-12-18 | bge_knn | loo/val | bf21a9 | 2026 | 0.0144 | 0.0376 | không | tune trên meta (D-015) |
| p2_loo_val_random | 2026-12-18 | random | loo/val | bf21a9 | 2026 | 0.0020 | 0.0065 | không | tune trên meta (D-015) |
| p2_gts_val_lightgcn | 2026-12-18 | lightgcn | gts/val | 1b0f27 | 2026 | 0.1475 | 0.1715 | không | tune trên meta (D-015) |
| p2_gts_val_ease | 2026-12-18 | ease | gts/val | 736b14 | 2026 | 0.1455 | 0.1691 | không | tune trên meta (D-015) |
| p2_gts_val_bpr_mf | 2026-12-18 | bpr_mf | gts/val | 06cc81 | 2026 | 0.1412 | 0.1644 | không | tune trên meta (D-015) |
| p2_gts_val_itemknn | 2026-12-18 | itemknn | gts/val | b413cc | 2026 | 0.1383 | 0.1531 | không | tune trên meta (D-015) |
| p2_gts_val_sasrec | 2026-12-18 | sasrec | gts/val | cf5181 | 2026 | 0.1244 | 0.1510 | không | tune trên meta (D-015) |
| p2_gts_val_mostpop | 2026-12-18 | mostpop | gts/val | bf21a9 | 2026 | 0.1216 | 0.1358 | không | tune trên meta (D-015) |
| p2_gts_val_recentpop | 2026-12-18 | recentpop | gts/val | bf21a9 | 2026 | 0.1204 | 0.1492 | không | tune trên meta (D-015) |
| p2_gts_val_gru4rec | 2026-12-18 | gru4rec | gts/val | cf5181 | 2026 | 0.1145 | 0.1324 | không | tune trên meta (D-015) |
| p2_gts_val_tfidf_knn | 2026-12-18 | tfidf_knn | gts/val | bf21a9 | 2026 | 0.0363 | 0.0416 | không | tune trên meta (D-015) |
| p2_gts_val_bge_knn | 2026-12-18 | bge_knn | gts/val | bf21a9 | 2026 | 0.0314 | 0.0344 | không | tune trên meta (D-015) |
| p2_gts_val_random | 2026-12-18 | random | gts/val | bf21a9 | 2026 | 0.0079 | 0.0118 | không | tune trên meta (D-015) |

## Rủi ro đang mở
| Rủi ro | Mức | Hành động |
|---|---|---|
| Ít user warm ở meta/val của GTS (378/490) | Cao | Đã chốt D-006; dùng bootstrap CI, augmentation, K-fold theo user |
| 1.4 chưa duyệt tay (100 dòng) | Thấp | Cuối tuần 3; không chặn Phase 2 |
| Key TMDB lộ trong hội thoại | Trung bình | Tạo lại key nếu chia sẻ log |
