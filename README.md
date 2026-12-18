# Movie RecSys (IT4613)
Spec: `IMPLEMENTATION_PLAN.md` · Tasks: `TASKS.md`

    cp .env.example .env     # điền TMDB_API_KEY (không commit)
    make setup && make test
    make eda
Dữ liệu thô tải tay từ grouplens.org vào `data/raw/_dl/` (ml-1m, ml-100k, ml-32m), giải nén theo `TASKS.md` 0.1.

## Pipeline dữ liệu (Phase 1)
    make data DS=ml-1m      # parse → TMDB map/fetch (cache) → core → BGE-M3 → splits → gates
    make data DS=ml-100k
Chạy lại không tốn API TMDB nhờ cache `data/raw/tmdb/` (cache không nằm trong git: chia sẻ qua Drive để tái lập). Duyệt tay mapping: điền `tmdb_id_manual` trong `data/interim/{ds}/mapping_review.csv` rồi chạy lại `scripts/build_tmdb.py`.

## Tài liệu
- `docs/data.md`: cách hệ thống xử lý dữ liệu, schema từng file, các giao thức chia dữ liệu.
- CI (`.github/workflows/ci.yml`) chạy ruff + pytest trên mỗi PR. Đổi dependency trong `pyproject.toml` thì chạy `make lock` và commit `uv.lock`.
- Phase 2: `make baselines DS=ml-1m` (cần `pip install -e ".[ml]"`), kết quả ở `results/baselines_summary.md`.
