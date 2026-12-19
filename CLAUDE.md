# CLAUDE.md – Hướng dẫn cho Claude Code trong repo này

Đồ án IT4613: hệ gợi ý phim lai 3 nhánh (CA-LightGCN, SASRec+CoSeRec-lite, Rocchio/nội dung) + LightGBM reranker + giải thích bằng LLM.
Nguồn sự thật: `IMPLEMENTATION_PLAN.md` (spec), `TASKS.md` (việc & thứ tự), `DECISION.md` (quyết định), `STATUS.md` (hiện trạng), `TRACKING.md` (theo dõi tiến độ & thí nghiệm). Đọc `STATUS.md` đầu mỗi phiên.

## Lệnh
- `make setup` – tạo `.venv` (uv, Python 3.10) và cài gói; `make test` – pytest; `make lint` – ruff; `make eda` – EDA ML-1M; `make data DS=ml-1m` – chạy cả pipeline Phase 1 (parse→TMDB→core→embedding→split→gates); `make lock` – cập nhật `uv.lock` sau khi đổi dependency (CI dùng `--frozen`). `make baselines DS=ml-1m` – Phase 2: tune trên meta, chấm val (KHÔNG chạy test). `python scripts/run_cold.py` – đánh giá cold-item/cold-user (đích cold mang tính test: cấu hình phải cố định trước, chạy một lần); `python scripts/export_branches.py` – xuất topk 3 nhánh; `python scripts/build_candidates.py` – Phase 4.1: union ứng viên 3 nhánh + candidate recall (meta/val; không đụng target test, D-022); `run_baselines.py --refresh-meta` – dựng lại dòng/artifact meta. Mô tả dữ liệu: `docs/data.md`.
- Chạy Python bằng `.venv/bin/python`. Dùng `-I` khi đọc dữ liệu tải về/không tin cậy.

## Quy tắc bắt buộc
1. **Chống rò rỉ là ưu tiên số 1.** Mọi thống kê phụ thuộc tương tác (popularity, co-occurrence, adjacency, Head/Mid/Tail, hard negative, user stats) chỉ tính trên `fit` của stage đang xét (`meta|val|test`). Chỉ metadata, $t_i$, centroid thực thể được tính toàn cục. Xem Phần 2.2.6 của plan.
2. **Tập test chạy đúng một lần** với cấu hình đã chốt trên val. Không tune trên test.
3. **Cấm dùng trường TMDB `vote_*`/`popularity`** trong model/feature (đo năm 2026, rò rỉ thời gian); chỉ hiển thị trong app (tiền tố `display_`).
4. **Rating:** ≥4 positive (w: 5→1.0, 4→0.6); 3 neutral (chỉ ở chuỗi đầu vào và mask đánh giá); ≤2 hard negative. Đánh giá full-ranking, mask mọi phim đã rated.
5. **Bí mật:** `.env` chứa TMDB key/token, đã git-ignore. Không in, không commit, không đưa vào log/URL gửi ra ngoài.
6. `data/raw/` bất biến. Pipeline tất định (seed 2026, tie-break rõ ràng) và chạy lại được.
7. Schema dữ liệu **đóng băng cuối tuần 3**; sau đó chỉ thêm cột, không đổi tên.
8. Mỗi model theo contract `Recommender` (`score`, `score_all`, `export_topk`) ở plan 5.2.
9. Đổi so với plan phải ghi vào `DECISION.md`; xong việc nào cập nhật `TRACKING.md` và `STATUS.md`.
10. Không commit/push khi chưa được yêu cầu.

## Quy ước dữ liệu đã chốt (xem DECISION.md D-006, D-009…D-013)
- Đọc dữ liệu qua `data/processed/{ds}/splits/{gts|loo|cold}/{meta|val|test}/` (fit/target/exclude/item_stats/user_stats/graph_edges/seq_*/item_neighbors). Không tự tính lại thống kê từ `interactions.parquet` toàn cục.
- Metric chính lọc `target.user_type == "warm"`; `natural_cold` dành cho KB1; `sparse` (1–4 sự kiện) báo riêng.
- `item_idx` bắt đầu từ 1 (0 = padding); `user_idx` từ 0. Embedding `item_content_bge-m3.npy` index trực tiếp bằng `item_idx`.
- Thứ tự trong cùng giây phá hòa bằng hash tất định, không theo `movie_id` (D-014). Baseline/model: `recsys.models.*` kế thừa `Recommender`; đánh giá chỉ qua `recsys.eval` (`export_topk` → `evaluate`). Early stopping chỉ dùng target của stage `meta` (D-015); test chạy qua `--final-test --i-know-test-runs-once`. Nhánh Phase 3: `lightgcn_ca`, `sasrec_cl`, `content_rocchio` (D-017); mô phỏng cold khi ID-dropout (`cold_sim`) là bắt buộc; không tune trên đích của protocol `cold` (dùng `splits/cold_dev` + `scripts/tune_cold_dev.py`, D-018); xuất topk stage test không được kèm tính metric.
- `pytest` (tests/test_data_gates.py) phải xanh sau mọi thay đổi pipeline dữ liệu.

## Bố cục
`src/recsys/{data,features,models,augment,fusion,explain,eval,utils}`, `configs/`, `scripts/`, `tests/`, `reports/`, `artifacts/`, `app/`; dữ liệu `data/{raw,interim,processed}` (không commit).
