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
| 2–6 | Baseline, 3 nhánh, fusion, LLM, ablation, demo | – | ☐ | xem `TASKS.md` |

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
| | | | | | | | | | |

## Rủi ro đang mở
| Rủi ro | Mức | Hành động |
|---|---|---|
| Ít user warm ở meta/val của GTS (378/490) | Cao | Đã chốt D-006; dùng bootstrap CI, augmentation, K-fold theo user |
| 1.4 chưa duyệt tay (100 dòng) | Thấp | Cuối tuần 3; không chặn Phase 2 |
| Key TMDB lộ trong hội thoại | Trung bình | Tạo lại key nếu chia sẻ log |
