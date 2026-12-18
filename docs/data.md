# Hệ thống xử lý dữ liệu

Tài liệu này mô tả cách dự án biến dữ liệu thô (MovieLens + TMDB) thành các file sẵn sàng cho mô hình. Phạm vi: toàn bộ Phase 1. Số liệu dưới đây lấy từ ML-1M, bản build sau khi đã duyệt tay mapping.

Đọc kèm: `DECISION.md` (lý do của từng lựa chọn, mục D-006, D-009 đến D-013) và `IMPLEMENTATION_PLAN.md` (đặc tả gốc).

## 1. Tổng quan

```
data/raw/                      (bất biến, không sửa tay)
  ml-1m/, ml-100k/             MovieLens
  ml-latest/links.csv          bảng nối movieId -> tmdbId/imdbId (từ ml-32m)
  tmdb/{movie,find,search}/    cache JSON mọi lần gọi TMDB
        │
        ▼  1.1 parse_movielens.py
data/interim/{ds}/             movies_ml, users_ml, ratings_clean
        │
        ▼  1.2–1.4 build_tmdb.py   (ánh xạ MovieLens -> TMDB, tải metadata, làm phẳng)
data/interim/{ds}/             tmdb_mapping, tmdb_flat, mapping_review.csv
        │
        ▼  1.5 build_core.py       (bảng lõi, nhãn, chỉ số)
data/processed/{ds}/           items, users, interactions
        │
        ▼  1.6 build_content.py    (văn bản item, embedding BGE-M3, centroid thực thể)
data/processed/{ds}/           item_text, embeddings/, lookup/
        │
        ▼  1.7–1.9 recsys.data.split  (chia dữ liệu, thống kê, đồ thị, chuỗi)
data/processed/{ds}/splits/{gts|loo|cold}/{meta|val|test}/
        │
        ▼  1.10 tests/test_data_gates.py   (kiểm tra rò rỉ và chất lượng)
```

Chạy toàn bộ: `make data DS=ml-1m` (khoảng 1,5–4 phút khi cache TMDB đã có, tùy đã cache mô hình BGE-M3 hay chưa). Lệnh này chạy các bước trên theo thứ tự rồi chạy test. Mọi tham số nằm ở `configs/data/{ds}.yaml`.

Quy ước chung:
- Seed cố định (`2026`). Chạy lại cho ra file giống hệt từng byte (đã kiểm bằng sha256).
- Mọi file lớn là Parquet. `data/raw`, `data/interim` và `data/processed` không commit. Chỉ `mapping_review.csv` được commit vì đó là kết quả duyệt tay.
- `item_idx` bắt đầu từ 1 (0 dành cho padding). `user_idx` bắt đầu từ 0.
- Bộ dữ liệu: ML-1M là bộ chính. ML-100K chỉ để debug và chạy thử nhanh.

## 2. Bước 1: đọc MovieLens (`parse_movielens.py`)

Đọc file thô và chuẩn hóa thành 3 bảng trong `data/interim/{ds}/`.

- **movies_ml:** tách tiêu đề dạng `"Matrix, The (1999)"` thành tên `The Matrix`, năm `1999` và tên phụ nếu có (ví dụ tên gốc nước ngoài trong ngoặc). Thể loại được tách thành danh sách.
- **users_ml:** giới tính, nhóm tuổi, nghề, zip.
- **ratings_clean:** mỗi dòng là một rating. Có thêm cột `same_ts_group` để đánh dấu các rating của cùng một user trong cùng một giây.

Lưu ý quan trọng: 62,9% user chấm xong toàn bộ trong chưa đầy một ngày, và 77,4% rating trùng giây với một rating khác của cùng user. Vì vậy thứ tự "trước sau" trong một phiên chỉ là xấp xỉ. Khi bảng lõi được dựng (bước 3), thứ tự trong cùng một giây được phá hòa bằng hash tất định của `(seed, user, movie)`, **không** theo `movie_id`. Sắp theo `movie_id` sẽ tạo ra quy luật giả "item kế tiếp có id lớn hơn", mà mô hình tuần tự học được dù thứ tự thật không ai biết (DECISION D-014). Có test riêng chặn lỗi này.

## 3. Bước 2: ánh xạ sang TMDB (`build_tmdb.py`)

MovieLens chỉ có tên, năm và thể loại. TMDB bổ sung đạo diễn, diễn viên, từ khóa, tóm tắt và poster. Các thông tin này cần cho nhánh dựa trên nội dung, cho việc cold-start và cho phần giải thích.

**Mapping theo tầng.** Mỗi tầng chỉ nhận kết quả khi vượt kiểm tra:

| Tầng | Cách làm | Điều kiện nhận |
|---|---|---|
| T1 | `links.csv` (ml-32m) cho ra `tmdbId` | tên khớp mờ ≥ 85 và lệch năm ≤ 1, hoặc imdb id khớp |
| T2 | tra TMDB theo imdb id (`/find`) | imdb id khớp |
| T3 | tìm theo tên và năm (`/search`) | điểm ≥ 0,85 và hơn ứng viên thứ hai ≥ 0,05; điểm < 0,95 thì đưa vào review |
| T4 | duyệt tay (`mapping_review.csv`, cột `tmdb_id_manual`) | do người điền |
| – | không map được | giữ ở dạng `ml_only` (thiếu đặc trưng nội dung, vẫn dùng được cho CF) |

Chạy lại script sẽ đọc `tmdb_id_manual` và áp dụng. Mọi lời gọi API đều được cache trên đĩa nên chạy lại không tốn thêm lượt gọi.

**Kết quả ML-1M:** 3.875/3.883 phim có TMDB (99,79%): links 3.826, imdb_find 11, search 30, manual 8, còn 8 phim không map được. ML-100K đạt 97,92%.

**Làm phẳng (`flatten.py`).** Mỗi phim TMDB được rút thành một dòng: thể loại, từ khóa, đạo diễn, diễn viên chính, quốc gia, ngôn ngữ, thời lượng, tóm tắt, tagline, poster. Ba trường `vote_average`, `vote_count`, `popularity` được đổi tên thành `display_*`. Chúng chỉ dùng để hiển thị trên giao diện, **không bao giờ** được đưa vào mô hình vì phản ánh độ nổi tiếng hiện tại và có thể làm rò thông tin tương lai.

## 4. Bước 3: bảng lõi (`build_core.py`)

### 4.1 Lọc người dùng
Chỉ giữ user có ít nhất 5 rating dương. Giữ 6.034/6.040 user (bỏ 6). Không lọc theo item, vì lọc item sẽ xóa đúng nhóm phim đuôi dài mà bài toán quan tâm.

### 4.2 Nhãn tương tác
| Rating | `label` | `y` | `w` | `gain` | Vai trò |
|---|---|---|---|---|---|
| 5 | pos | 1 | 1,0 | 2 | cạnh đồ thị, mục tiêu đánh giá, mẫu dương |
| 4 | pos | 1 | 0,6 | 1 | như trên, trọng số thấp hơn |
| 3 | neutral | -1 | 0 | 0 | có trong chuỗi và trong danh sách loại trừ; **không** là cạnh, mục tiêu hay mẫu âm |
| ≤ 2 | neg | 0 | 0 | 0 | mẫu âm khó |

`gain` dùng cho nDCG. Ý nghĩa của rating 3 là "đã xem, không rõ thích hay không", nên mô hình không được coi nó là tín hiệu dương hay âm, nhưng item đó vẫn không nên được gợi ý lại.

ML-1M: 999.943 tương tác, gồm pos 575.272, neutral 261.160 và neg 163.511.

### 4.3 Các cột tính sẵn
- `seq_pos`: thứ tự của tương tác trong chuỗi của user (0, 1, 2, ...), sắp theo `(ts, hash tất định)`.
- `pos_rank_from_end`: thứ hạng tính từ cuối, chỉ trên các tương tác dương (1 = dương cuối cùng). Giao thức LOO dùng cột này.

### 4.4 Bảng item (`items.parquet`)
3.883 item, trong đó 3.705 item có ít nhất một rating (`in_eval_catalog`) và là tập ứng viên khi xếp hạng. Các nhóm cột:
- Định danh: `item_idx`, `movie_id`, `tmdb_id`.
- Nội dung: `title`, `year`, `genres`, `genre_mask` (bitmask), `keywords`, `directors`, `cast`, `countries`, `runtime`, `overview`, `tagline`.
- Cờ chất lượng: `has_tmdb`, `has_overview`, `has_director`, `has_cast`, `has_poster`, `meta_source` (`tmdb` hoặc `ml_only`).
- Chỉ để hiển thị: `display_vote_*`, `display_popularity`, `poster_path`, `overview_vi` (đang rỗng, sẽ fetch ở Phase 6).
- `n_ratings_total`: chỉ dùng cho EDA, **cấm dùng làm đặc trưng** vì tính trên toàn bộ dữ liệu.

## 5. Bước 4: biểu diễn nội dung (`build_content.py`)

1. **Văn bản item (`item_text`).** Ghép các trường tĩnh theo template v1, ví dụ:
   `Title: Toy Story (1995). Genres: Animation, ... Director: John Lasseter. Cast: ... Country: US. Keywords: ... Overview: ...`.
   Template không chứa điểm đánh giá hay độ phổ biến. Cột `text_fields` ghi trường nào có mặt, `text_sha1` để phát hiện thay đổi.
2. **Embedding.** Mã hóa văn bản bằng BGE-M3, ra vector 1024 chiều, chuẩn hóa L2, lưu ở `embeddings/item_content_bge-m3.npy` với kích thước `3884 × 1024`. Hàng 0 là padding. Hàng `i` ứng với `item_idx = i`, nên có thể index trực tiếp. Metadata (mô hình, độ dài tối đa, sha256) nằm ở `.meta.json`. Văn bản dài nhất là 319 token (giới hạn 512).
3. **Centroid thực thể.** Với mỗi đạo diễn (≥ 2 phim), diễn viên (≥ 2 phim), quốc gia và thể loại (trừ `UNK`), tính vector trung bình của các phim liên quan (`entity_centroids_bge-m3.npy`, danh mục ở `entity_index.parquet`). Có 3.854 thực thể (actor 2.999, director 762, country 75, genre 18). Nhánh ràng buộc dùng chúng làm điểm xuất phát cho Rocchio khi user chỉ khai báo thể loại hay đạo diễn.
4. **Evidence pack (`lookup/item_evidence.parquet`).** Dữ kiện đã chuẩn hóa mỗi item (tên, năm, thể loại, đạo diễn, diễn viên, quốc gia, từ khóa, tóm tắt ngắn) cho phần giải thích bằng LLM. `lookup/entity_vocab.json` phục vụ gợi ý tự động khi nhập đạo diễn/thể loại.

## 6. Bước 5: chia dữ liệu và thống kê (`recsys.data.split`)

### 6.1 Nguyên tắc chống rò rỉ
Hệ thống có ba tầng huấn luyện: các mô hình cơ sở, bộ trộn LightGBM, và đánh giá cuối. Để tránh rò rỉ, dữ liệu chia theo ba **stage** nối tiếp: `meta → val → test`.

- Mỗi stage có tập **fit** riêng. Mô hình cơ sở được huấn luyện lại trên fit của từng stage.
- Bộ trộn LightGBM chỉ học ở stage `meta`. Stage `val` để chọn siêu tham số. Stage `test` chỉ chạy **một lần**.
- Mọi thống kê phụ thuộc tương tác (độ phổ biến, nhóm Head/Mid/Tail, đồ thị, láng giềng, chuỗi) chỉ được tính từ `fit` của chính stage đó. Hàm tính thống kê chỉ nhận `fit` làm đầu vào, nên không có cách nào đọc dữ liệu tương lai.

### 6.2 Ba giao thức

**GTS: chia theo thời gian toàn cục.** Lấy phân vị 0,7 / 0,8 / 0,9 của `ts` làm mốc T1 < T2 < T3.

| Stage | fit | target |
|---|---|---|
| meta | `ts < T1` | tương tác dương trong `[T1, T2)` |
| val | `ts < T2` | tương tác dương trong `[T2, T3)` |
| test | `ts < T3` | tương tác dương từ `T3` trở đi |

Giao thức này sát thực tế nhất (huấn luyện trên quá khứ, dự đoán tương lai). Nhược điểm: vì phần lớn user chấm xong trong một ngày, số user "warm" ở stage meta và val chỉ còn 378 và 490 (test: 1.156). Quyết định này được thử với các mốc khác nhưng kết quả còn tệ hơn (DECISION D-006), nên giữ 70/80/90. Khi báo cáo kết quả trên GTS cần dùng khoảng tin cậy bootstrap.

**LOO-3: bỏ lại 3 mục dương cuối.** Với mỗi user, ba tương tác dương cuối cùng lần lượt là target của `meta` (thứ 3 từ cuối), `val` (thứ 2) và `test` (cuối cùng). fit là mọi tương tác đứng trước target. Cả 6.034 user có mặt ở mọi stage, nên số liệu ổn định hơn GTS. Chạy song song với GTS.

**Cold: người dùng mới và item mới.** Một stage `test` duy nhất:
- **Item lạnh:** 10% catalog (370 item), chọn ngẫu nhiên có phân tầng theo độ phổ biến từ các item có ≥ 5 rating dương. Các item này **hoàn toàn vắng mặt trong fit**. Target là mọi rating dương của user thường dành cho item lạnh (57.550 dòng, 4.758 user).
- **User lạnh:** 10% user (604), phân tầng theo 4 phân vị số rating. Các user này vắng mặt trong fit. Mỗi user có `onboarding_items` (5 phim dương đầu tiên) và thông tin khai báo (`declared_genres`, `declared_directors`). Lịch sử quan sát giả lập ở 4 mức `n_obs` ∈ {0, 1, 3, 5} (`cold_user_history`). Target là tối đa 20 phim dương sau giai đoạn onboarding.
- **val_warm:** 10% user còn lại, bỏ phim dương cuối ra làm target (543 user), để chọn siêu tham số mà không đụng vào tập lạnh.

### 6.3 Các file trong mỗi `splits/{protocol}/{stage}/`

| File | Nội dung |
|---|---|
| `fit.parquet` | Tương tác dùng để huấn luyện và tính thống kê (cùng cột với `interactions`) |
| `target.parquet` | Đáp án: `user_idx, item_idx, rating, gain, ts, is_first_in_window, user_type, target_pop_group` |
| `exclude.parquet` | Với mỗi user đánh giá, danh sách item không được xếp hạng (mọi thứ user đã tương tác trong fit, gồm cả rating 3 và âm) |
| `item_stats.parquet` | `pop, pop_pos, log_pop, recent_pop_30d, mean_rating, first_ts_in_fit, pop_rank, pop_group` |
| `user_stats.parquet` | `n_u, n_pos, n_neutral, n_neg, mean/std_rating, genre_entropy, tail_ratio, first/last_ts` |
| `graph_edges.parquet` | Cạnh user-item cho đồ thị (chỉ tương tác dương), kèm trọng số `w` |
| `seq_train.parquet` | Chuỗi huấn luyện mỗi user: `item_seq, rating_seq, ts_seq, loss_mask, seq_len`, tối đa `max_len + 1` phần tử cuối |
| `seq_eval.parquet` | Chuỗi đầu vào lúc đánh giá, đệm trái bằng 0 đến độ dài cố định (`max_len` = 200 cho ML-1M) |
| `item_neighbors.npz` | 20 láng giềng gần nhất mỗi item, và ma trận đồng xuất hiện |
| `manifest.json` | sha256, số dòng mỗi file, git commit, hash cấu hình |

Giải thích thêm:
- **`user_type`** của mỗi dòng target: `warm` (≥ 5 tương tác trong fit), `sparse` (1–4), `natural_cold` (0, user chưa xuất hiện trong fit). Chỉ số chính chỉ tính user `warm`. `natural_cold` dùng để đánh giá cold-start tự nhiên ở GTS. `sparse` báo riêng.
- **`is_first_in_window`:** dòng đầu tiên của user trong cửa sổ target, cho các biến thể đánh giá theo "mục kế tiếp".
- **`pop_group`:** chia item theo *tỷ lệ tương tác*, không theo số item: Head là nhóm phổ biến nhất cho đến khi đủ 20% tổng tương tác (113 item ở ML-1M), Tail là nhóm ít phổ biến nhất chiếm 20% cuối (2.524 item), Mid là phần còn lại (60%). Item chưa có tương tác nào trong fit thuộc nhóm `cold`. Nhóm được tính lại ở từng stage, và `target_pop_group` trong target dùng nhóm của stage đó.
- **Hàng xóm item** kết hợp 0,5 × độ tương tự cosine của embedding nội dung và 0,5 × độ đồng xuất hiện chuẩn hóa (trong cửa sổ 5 mục dương). Item không có đồng xuất hiện chỉ dùng cosine.
- **`splits/cold_dev/` (bản dùng để tune):** cùng cấu trúc với `cold/` nhưng xây từ các sự kiện trước mốc T1 của GTS meta, đã bỏ mọi item/user của split cold thật (rời nhau hoàn toàn), vẽ lại 325 cold item và 416 cold user. Dùng để chọn siêu tham số cho phần cold-start; đích của `cold/` chỉ được chạy một lần (D-018).
- **File riêng của `splits/cold/`:** `cold_items.parquet`, `cold_users.parquet`, `target_cold_item.parquet`, `target_cold_user.parquet`, `cold_user_history.parquet`, `val_warm_target.parquet`, `exclude_cold_user.parquet`.

### 6.4 Số liệu ML-1M

| Giao thức | Stage | User warm | Dòng target |
|---|---|---|---|
| GTS | meta / val / test | 378 / 490 / 1.156 | 55.138 / 57.777 / 54.442 |
| LOO-3 | meta / val / test | 6.034 mỗi stage | 6.034 mỗi stage |
| Cold | test | 4.758 user × 370 item lạnh | 57.550 (item lạnh); 11.088 (user lạnh, 603 user) |

## 7. Bước 6: kiểm tra tự động (`tests/test_data_gates.py`)

24 test trong `tests/test_data_gates.py` (+ 2 test dữ liệu thô trong `tests/test_data_raw.py` = tổng 26 test), chạy trên cả ML-1M và ML-100K. Test tính lại các đại lượng từ dữ liệu thô bằng code riêng, không dùng chung code sinh dữ liệu. Các nhóm kiểm tra chính:

- Số dòng dữ liệu thô khớp số công bố (1.000.209 rating cho ML-1M).
- Ít nhất 98% item được map sang TMDB.
- **Không rò rỉ thời gian:** fit của GTS nằm hoàn toàn trước cửa sổ target. LOO: mọi dòng fit đứng trước target của user đó.
- **Thống kê chỉ từ fit:** tính lại `item_stats` độc lập từ `fit` rồi so sánh với file.
- Target không nằm trong fit; `exclude` chứa đủ item đã thấy; fit stage sau chứa fit stage trước (lồng nhau).
- Ngữ nghĩa nhãn (rating 3 không là cạnh hay target), ràng buộc Head/Tail (đúng ngưỡng 20% và tối thiểu).
- Cold: user và item lạnh không có trong fit.
- Văn bản item không chứa trường bị cấm (`vote_*`, `display_*`); embedding đúng kích thước và đã chuẩn hóa.
- Định dạng file chuỗi.

Đã làm *negative control*: chèn thủ công một dòng tương lai vào fit, test báo lỗi như mong đợi. Sau đó khôi phục file.

Test tự bỏ qua (skip) khi chưa có `data/processed`, nên CI trên GitHub vẫn xanh dù không có dữ liệu.

## 8. Cách dùng dữ liệu trong code mô hình

Quy tắc:
1. Đọc dữ liệu qua `data/processed/{ds}/splits/{protocol}/{stage}/`. **Không** tự tính thống kê từ `interactions.parquet` (toàn cục, chứa tương lai).
2. Metric chính chỉ lọc `target.user_type == "warm"`.
3. Không dùng `display_*` hay `n_ratings_total` làm đặc trưng.
4. Khi xếp hạng, loại các item trong `exclude` và chỉ xét item có `in_eval_catalog`.

Ví dụ:

```python
import pandas as pd, numpy as np
from recsys.utils.io import processed

d = processed("ml-1m") / "splits/loo/meta"
fit = pd.read_parquet(d / "fit.parquet")
tgt = pd.read_parquet(d / "target.parquet")
ex = pd.read_parquet(d / "exclude.parquet").set_index("user_idx")["items"]
T = np.load(processed("ml-1m") / "embeddings/item_content_bge-m3.npy")  # T[item_idx]
```

## 9. Tái tạo dữ liệu từ đầu

1. Tải ML-1M, ML-100K và `ml-latest` (lấy `links.csv`) vào `data/raw/`. Hướng dẫn trong `README.md`.
2. Tạo `.env` từ `.env.example` và điền khóa TMDB. Khóa không bao giờ được commit.
3. `make setup` rồi `uv pip install -p .venv -e ".[ml]"` (cần torch để tạo embedding).
4. `make data DS=ml-1m`.
5. Muốn sửa mapping: điền `tmdb_id_manual` trong `data/interim/{ds}/mapping_review.csv`, rồi chạy lại `make data DS=ml-1m`.

Sau mọi thay đổi pipeline dữ liệu, `make test` phải xanh.

## 10. Hạn chế đã biết

- Số user warm ở stage meta và val của GTS thấp (378 và 490) vì thời gian chấm rất tập trung. Dùng LOO-3 làm giao thức song song và báo cáo khoảng tin cậy.
- 8 phim ML-1M không map được sang TMDB (`ml_only`); 3 cặp phim bị MovieLens ghi trùng (811/860, 1741/1795, 1758/2563) được giữ thành các item riêng.
- Rating 3 chiếm 26% nhưng không được dùng làm tín hiệu học, nên mô hình mất một phần thông tin (có chủ ý, xem DECISION).
- `overview_vi` chưa có. ML-100K chưa duyệt tay phần mapping (79 dòng), chỉ dùng để debug.
