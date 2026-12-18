# IT4613 – Hệ gợi ý phim cá nhân hóa
# Kế hoạch triển khai & Đặc tả kỹ thuật (Implementation Plan & Technical Specification)

> Phiên bản: v1.0 (2026-12-17) · Dựa trên bản đề xuất `IT4163.2.pdf`
> Phạm vi: ML-1M (bộ chính), ML-100K (debug) + TMDB metadata
> Quy ước: `item_idx`, `user_idx` là chỉ số nội bộ; `[A]` = thay đổi so với đề xuất gốc (kèm lý do).

---

## Mục lục
1. [Đánh giá & tinh chỉnh kiến trúc](#phần-1-đánh-giá--tinh-chỉnh-kiến-trúc)
2. [Pipeline xử lý dữ liệu (TRỌNG TÂM)](#phần-2-pipeline-xử-lý-dữ-liệu-trọng-tâm)
3. [Lộ trình triển khai theo phase](#phần-3-lộ-trình-triển-khai-theo-phase)
4. [Thực nghiệm, baseline & ablation](#phần-4-thực-nghiệm-baseline--ablation)
5. [Phân công & quản lý rủi ro](#phần-5-phân-công--quản-lý-rủi-ro)
6. [Cấu trúc repository](#phần-6-cấu-trúc-repository)

---

## Phần 1: Đánh giá & tinh chỉnh kiến trúc

### 1.1 Điểm mạnh của đề xuất gốc
- Bám sát 4 kịch bản thực tế, mỗi kịch bản có một thành phần chịu trách nhiệm rõ ràng (KB1/KB4 ↔ Nhánh 3, KB2 ↔ Nhánh 1, KB3 ↔ Nhánh 2).
- Dùng chung một vector nội dung $t_i$ cho mọi nhánh → giảm thưa, hỗ trợ cold-start item, nhất quán.
- Có ý thức về hạn chế của dữ liệu (timestamp là thời điểm chấm điểm, không phải lúc xem), về hallucination của LLM, về long-tail.
- Kế hoạch đánh giá đầy đủ (2 giao thức chia, nhóm Head/Mid/Tail, kiểm định thống kê).

### 1.2 Điểm quá phức tạp / rủi ro kỹ thuật và cách xử lý

| # | Vấn đề | Mức rủi ro | Phân tích | Quyết định |
|---|---|---|---|---|
| R1 | **Rò rỉ dữ liệu khi xếp chồng Nhánh 1 → Nhánh 2 → LightGBM** | Rất cao | Nếu LightGBM học trên điểm số do base model tính *trên chính các tương tác nó đã train*, điểm số sẽ "quá đẹp" (in-sample), reranker học tin tuyệt đối vào base model và sụp đổ ở test. Tương tự, $e_u$ từ LightGCN đưa vào SASRec phải được train trên đúng cùng tập fit. | Áp dụng **chia 4 cửa sổ** (`base → meta → val → test`) và **refit** base model ở mỗi stage (mục 2.2.3). Mọi thống kê phụ trợ tính theo stage. |
| R2 | **Chi phí CoSeRec** | Trung bình | CoSeRec gốc có *online item-correlation update* (cập nhật tương quan bằng embedding đang học) → phức tạp, chậm. Augment Substitute/Insert cần top-k láng giềng. | `[A]` Bỏ online update; dùng **bảng láng giềng offline** (top-20) trộn cosine($t_i$) + co-occurrence (tính trên tập fit). Augment làm on-the-fly trong DataLoader (CPU, rẻ). Chi phí ≈ 2× SASRec – chấp nhận được trên ML-1M. |
| R3 | **Rating 3 sao** | Trung bình | Đề xuất chưa nói rõ. Rating 3 chiếm ~26% ML-1M: bỏ hẳn làm chuỗi bị đứt và mất tín hiệu "đã xem"; coi là positive làm nhiễu nhãn; coi là negative thì sai ngữ nghĩa. | `[A]` Rating 3 = **neutral**: giữ trong **chuỗi đầu vào** (tín hiệu tiêu thụ) và trong **mask đánh giá**; **không** là cạnh đồ thị, **không** là target, **không** là negative. (Có ablation.) |
| R4 | **LSTUR fusion (ghép $e_u$ vào SASRec)** | Trung bình | Tạo phụ thuộc Nhánh 2 vào Nhánh 1 (phải train tuần tự, rò rỉ nếu sai stage), làm điểm hai nhánh tương quan cao → reranker ít lợi. | Giữ nhưng là **tùy chọn** (`use_long_term: true/false`) có gate; $e_u$ **frozen**, lấy từ LightGCN của **cùng stage**. Mặc định đánh giá cả 2, chọn theo val. |
| R5 | **LightGBM với cổng mềm $\ln n_u$** | Thấp | GBDT tự học tương tác phi tuyến với feature $\ln n_u$; một "cổng" thủ công là thừa. Tuy vậy ML-1M có mọi user ≥ 20 rating → reranker không thấy user ít lịch sử. | `[A]` Cổng mềm chỉ dùng trong **baseline fusion tuyến tính** (Gated-Linear). Với LightGBM: đưa $\ln n_u$ làm feature + (tùy chọn) **tăng cường cắt cụt lịch sử** cho dữ liệu meta (n ∈ {3,5,10}) để reranker học hành vi cold/warm. |
| R6 | **Baseline dàn trải** (10 baseline) | Trung bình | NeuMF được chứng minh yếu hơn MF tinh chỉnh tốt (Rendle et al., 2020); UserKNN gần như trùng vai trò ItemKNN; BERT4Rec train lâu, khó tái lập. | `[A]` Bỏ UserKNN, NeuMF chuyển "optional"; **thêm EASE^R** (mạnh, rẻ, 1 nghiệm đóng); BERT4Rec "optional". |
| R7 | **TMDB metadata là dữ liệu "tương lai"** | Cao (dễ bỏ sót) | `vote_average`, `vote_count`, `popularity` của TMDB được đo năm 2026, ML-1M thu năm 2000–2003 → dùng làm feature là **rò rỉ thời gian** + thiên lệch phổ biến. | Chỉ dùng **trường nội dung tĩnh** (overview, genres, director, cast, keywords, country, runtime, year). Các trường TMDB-popularity **cấm** dùng trong model/feature (chỉ hiển thị trong app). |
| R8 | **Đánh giá sampled metrics** | Cao | Sampled (1 pos + 100 neg) cho xếp hạng mô hình sai lệch (Krichene & Rendle, 2020). | **Full-ranking** trên toàn catalog, mask các phim đã rated. |
| R9 | **LOO có rò rỉ thời gian toàn cục** | Trung bình | Test item của user A có thể xảy ra trước tương tác train của user B (Ji et al., 2023). | Giữ LOO để so sánh với văn liệu sequential (KB3), nhưng **Global Temporal Split (GTS) là giao thức chính** cho kết luận cuối và cho toàn bộ pipeline fusion. |
| R10 | **LLM giải thích: nặng, chậm, bịa** | Trung bình | LLM 7B+ chạy chậm trên máy sinh viên; LLM tự "suy luận" lý do dễ bịa. | `[A]` LLM **chỉ diễn đạt lại** "evidence pack" do hệ thống trích xuất có tính tất định; dùng **Qwen2.5-1.5B/3B-Instruct** (hoặc Qwen3-1.7B/4B), structured output theo JSON schema (grammar-constrained), validator + template fallback; **sinh offline & cache** cho demo. |
| R11 | **Cold-start item trong LightGCN** | Thấp | $e_i^{(0)} = e^{ID}_i + f_\theta(t_i)$: với phim mới $e^{ID}_i$ là nhiễu khởi tạo, không phải 0. | `[A]` **ID-dropout** (p=0.2) khi train (kiểu DropoutNet) + đặt $e^{ID}_i = 0$ cho phim mới ở inference → mô hình biết chỉ dựa vào $f_\theta(t_i)$. |
| R12 | **Biểu diễn $q_0$ (thể loại/đạo diễn/diễn viên) trong Rocchio** | Trung bình | Encode chuỗi "Comedy" bằng BGE-M3 cho vector lệch phân bố so với vector phim (văn bản dài). | `[A]` $q_0$ = **trung bình $t_i$ của các phim chứa thực thể đó** (centroid trên catalog – không dùng tương tác nên không rò rỉ). Encode trực tiếp tên chỉ là fallback. |
| R13 | **Mọi nhánh phải chấm điểm được mọi ứng viên** | Trung bình | Nếu nhánh b chỉ trả top-M, ứng viên từ nhánh khác bị thiếu feature (NaN) → reranker học "cờ nguồn" thay vì chất lượng. | Contract: mỗi nhánh cung cấp `score(u, items)` cho **item bất kỳ** (đều là dot-product/cosine, rẻ) → feature đầy đủ, không NaN. |

### 1.3 Kiến trúc chốt (Final Architecture)

```
                       ┌──────────────────────────── OFFLINE ───────────────────────────┐
 ML ratings ──► clean ─► labels/weights ─► split (stage: meta | val | test) ─► fit set │
 TMDB JSON ──► map/flatten ─► items.parquet ─► item text ─► BGE-M3 ─► t_i (L2-norm)   │
                       └────────────────────────────────────────────────────────────────┘
                                 │ fit set của stage s (chỉ quá khứ)
     ┌───────────────────────────┼──────────────────────────────────┐
     ▼                           ▼                                  ▼
 Nhánh 1 (dài hạn)         Nhánh 2 (ngắn hạn)                Nhánh 3 (nội dung/cold)
 CA-LightGCN               SASRec + CoSeRec-lite             Constraint filter + relax
 e_i0 = e_ID + MLP(t_i)    item emb = e_ID + W t_i           q = αq0 + βt⁺ − γt⁻
 ID-dropout, 3 layers      Crop/Mask/Reorder/Sub/Insert      cosine(q, t_i) (+λ·log pop)
 weighted sampled-softmax  L = L_next + β L_cl               
 (rand + hard neg r≤2)     [opt] gate(h_u, e_u frozen)       
     │ top-100 + score(u,·)      │ top-100 + score(u,·)            │ top-100 + score(u,·)
     └───────────────┬───────────┴──────────────────┬───────────────┘
                     ▼                              ▼
        Candidate union (~200–250/user)   Router theo n_u (cold: n_u=0 → chỉ Nhánh 3)
                     ▼
        Feature builder (điểm & rank 3 nhánh, pop, sim, ln n_u, khớp genre/director/cast, cooc…)
                     ▼
        LightGBM LambdaRank  (so sánh: Linear, Gated-Linear, RRF)
                     ▼
        Top-K  ──►  Evidence extractor (tất định) ──► Qwen-1.5B/3B JSON ──► Validator ──► (fallback template)
                     ▼
        Streamlit demo (KB1–KB4) · đọc artifact precomputed + inference nhẹ
```

**Routing (inference & demo):**

| Trạng thái user | Nguồn gợi ý | Ghi chú |
|---|---|---|
| $n_u = 0$ (KB1) | Nhánh 3 với $q = q_0$ + bộ lọc ràng buộc | Không có lịch sử |
| $1 \le n_u < 5$ | Gated-Linear(Nhánh 3 Rocchio, SASRec inductive, MostPop) | SASRec suy luận được trên chuỗi ngắn mà không cần train lại; LightGCN dùng *fold-in* $e_u = \text{mean}(e_i)$ |
| $n_u \ge 5$ (KB2/KB3) | Full pipeline + LightGBM | |
| Phim mới (KB4) | Nhánh 1 với $e^{ID}=0$ + Nhánh 3 | Đánh giá riêng theo giao thức cold-item |

---

## Phần 2: Pipeline xử lý dữ liệu (TRỌNG TÂM)

### 2.0 Nguyên tắc chung (bắt buộc với mọi script)
1. **Tất định:** seed toàn cục `SEED=2026`; mọi sort phải có khóa phá hòa (tie-break) rõ ràng.
2. **Bất biến raw:** không bao giờ sửa `data/raw/`. Mọi bước là hàm `input files → output files`, chạy lại được (`make data DS=ml-1m`).
3. **Một nguồn sự thật cho ID:** `item_idx`/`user_idx` sinh **một lần từ catalog** (không từ tương tác) → không phụ thuộc split.
4. **Thống kê phụ thuộc tương tác (popularity, co-occurrence, adjacency, head/mid/tail, hard negatives, user stats) chỉ tính trên `fit` của từng stage.** Thứ duy nhất được tính toàn cục là thứ *không dùng tương tác* (metadata, $t_i$, centroid thực thể).
5. **Manifest:** mỗi thư mục output có `manifest.json` (tham số, số dòng, sha256, git commit, thời điểm chạy).
6. **Data quality gates** (mục 2.1.8) là `pytest` – pipeline fail nếu vi phạm.

---

### 2.1 Tích hợp & làm sạch dữ liệu

#### 2.1.1 Nguồn dữ liệu raw

| Nguồn | File | Định dạng gốc | Ghi chú quan trọng |
|---|---|---|---|
| ML-1M | `ratings.dat` | `UserID::MovieID::Rating::Timestamp` | 1,000,209 dòng; 6,040 user; 3,706 phim được rate; mỗi user ≥ 20 rating; timestamp Unix giây (≈ 2000-04 → 2003-02) |
| ML-1M | `movies.dat` | `MovieID::Title (Year)::G1\|G2` | **encoding latin-1**; 3,883 phim (→ **177 phim không có rating nào** = cold item tự nhiên, dùng cho demo KB4); 18 thể loại |
| ML-1M | `users.dat` | `UserID::Gender::Age::Occupation::Zip` | Age là mã nhóm (1,18,25,35,45,50,56) |
| ML-100K | `u.data` | tab: `user item rating ts` | 100,000 dòng; 943 user; 1,682 phim |
| ML-100K | `u.item` | `\|`: id\|title\|release_date\|video_date\|IMDb_URL\|19 cờ genre | latin-1; genre có "unknown"; IMDb URL là URL tìm kiếm (không có imdbId) |
| ML-100K | `u.user` | `\|`: id\|age\|gender\|occupation\|zip | |
| MovieLens latest | `links.csv`, `movies.csv` (từ `ml-latest` hoặc `ml-32m`) | CSV | `movieId,imdbId,tmdbId` – dùng để map |
| TMDB API v3 | `/movie/{id}?append_to_response=credits,keywords,release_dates` | JSON | Cache nguyên JSON; API key trong `.env` |

> Lưu ý: số liệu trên là con số công bố của GroupLens; EDA (Phase 0) phải xác nhận lại và ghi vào `reports/eda_*.md`.

#### 2.1.2 Parse & chuẩn hóa MovieLens

**Bước P1 – Parse:**
- Đọc `.dat` bằng `pd.read_csv(sep="::", engine="python", encoding="latin-1", header=None)`.
- `year`: regex `r"\((\d{4})\)\s*$"` trên title; `title_raw` giữ nguyên.
- `title_clean`: bỏ năm cuối; xử lý mạo từ đảo `"Matrix, The"` → `"The Matrix"` (regex `^(.*), (The|A|An|Les|La|Le|Il|Das|Der|Die|El|L')$`); tách tên thay thế trong ngoặc `"City of Lost Children, The (Cité des enfants perdus, La)"` → `title_clean="The City of Lost Children"`, `title_alt="La Cité des enfants perdus"` (dùng cho fuzzy match).
- `genres_ml`: split `|` → list; ML-100K: chuyển 19 cờ one-hot thành list, bỏ "unknown".
- Chuẩn hóa genre ML-100K về tên ML-1M (`Children's`, `Sci-Fi`, `Film-Noir`… đã trùng; kiểm tra bằng assert tập genre).

**Bước P2 – Làm sạch tương tác:**
- Assert: không trùng `(user, movie)` (MovieLens không có rating lặp; nếu có → giữ bản có timestamp mới nhất, log số dòng).
- Assert rating ∈ {1..5}, timestamp > 0, mọi `MovieID` trong ratings tồn tại trong movies.
- `datetime = pd.to_datetime(ts, unit="s", utc=True)`.
- **Thứ tự sự kiện tất định:** sort theo `(user_id, timestamp, movie_id)`; gán `seq_pos` (0..n_u−1). ML-1M có rất nhiều rating cùng giây (user chấm hàng loạt) → thứ tự trong cùng giây là *nhân tạo*; ghi rõ trong báo cáo (đây cũng là lý do phép Reorder của CoSeRec hợp lý).
- Thêm cột `same_ts_group` (số rating cùng timestamp) để EDA định lượng vấn đề này.

#### 2.1.3 Mapping MovieLens → TMDB

Chiến lược nhiều tầng, mỗi phim lưu `map_method` + `map_confidence`:

| Tầng | Áp dụng | Cách làm | Tiêu chí chấp nhận |
|---|---|---|---|
| T1 – `links.csv` trực tiếp | ML-1M | ID phim ML-1M dùng chung không gian `movieId` với `ml-latest` → join `movieId` lấy `tmdbId`, `imdbId` | Kiểm chứng chéo: title_clean (hoặc title_alt) vs title/original_title TMDB có `rapidfuzz.fuzz.token_sort_ratio ≥ 85` **và** \|year_ML − year_TMDB\| ≤ 1 → `confidence=1.0`. Không khớp → xuống T2. |
| T1' – title+year qua `movies.csv` | ML-100K (ID khác không gian) | Chuẩn hóa title cả hai phía (lowercase, bỏ dấu câu, đảo mạo từ), join theo `(title_norm, year)`; nếu nhiều kết quả → chọn tỷ lệ fuzzy cao nhất | Như trên |
| T2 – qua imdbId | Khi có `imdbId` nhưng `tmdbId` rỗng/sai | `GET /find/tt{imdbId:07d}?external_source=imdb_id` | Kết quả duy nhất + year lệch ≤ 1 → `confidence=0.95` |
| T3 – TMDB search | Còn lại | `GET /search/movie?query={title_clean}&primary_release_year={year}`; nếu rỗng → thử `title_alt`, rồi bỏ `year` | Lấy top-5, chấm `score = 0.7·fuzzy/100 + 0.3·[|Δyear|≤1]`; nhận nếu `score ≥ 0.85` và cách ứng viên thứ 2 ≥ 0.05 → `confidence=score` |
| T4 – Review tay | `0.6 ≤ score < 0.85` hoặc nhập nhằng | Xuất `data/interim/{ds}/mapping_review.csv` (≤ ~50 dòng kỳ vọng), nhóm điền cột `tmdb_id_manual` | Commit file review vào git để tái lập |
| T5 – Không map được | Còn lại | `tmdb_id = NULL`, `meta_source="ml_only"` | Phim vẫn nằm trong catalog, text chỉ có title + genres + year |

- **Mục tiêu chất lượng:** ≥ 98% phim ML-1M map được với `confidence ≥ 0.85`; báo cáo bảng tỷ lệ theo tầng. Nếu tỷ lệ T5 > 2% → xem lại chuẩn hóa title.
- **Kiểm tra trùng:** hai `movie_id` cùng map vào một `tmdb_id` → đưa cả hai vào review (thường là bản re-release).
- **Fetch TMDB:** `requests` + retry backoff (429/5xx), giới hạn ~20 req/s, cache `data/raw/tmdb/movie/{tmdb_id}.json`; bỏ qua nếu file đã tồn tại → chạy lại không tốn API. Lấy thêm `language=vi-VN` cho overview tiếng Việt (chỉ để hiển thị app, không dùng cho embedding mặc định).
- **Snapshot:** ghi `tmdb_snapshot_date` vào manifest; vì TMDB thay đổi theo thời gian, nhóm **chia sẻ `tmdb_flat.parquet` đã chốt** (Google Drive/DVC) thay vì mỗi người tự fetch → tái lập tuyệt đối.
- **Điều khoản TMDB:** app phải hiện logo/ghi chú "This product uses the TMDB API but is not endorsed or certified by TMDB."

#### 2.1.4 Flatten TMDB & xử lý thiếu dữ liệu

Trường trích xuất: `overview, tagline, genres[].name, keywords[].name, credits.crew(job=="Director").name, credits.cast(order<5).name, production_countries[].iso_3166_1, original_language, runtime, release_date, poster_path` (+ `vote_*`, `popularity` lưu riêng với tiền tố `display_` – **cấm dùng trong model**).

| Tình huống | Xử lý trong dữ liệu | Xử lý trong text embedding | Xử lý trong feature/app |
|---|---|---|---|
| Phim không có trên TMDB (T5) | `meta_source="ml_only"`, mọi trường TMDB null | Text = Title + Year + Genres | `has_tmdb=0`; ảnh placeholder |
| `overview` null/rỗng/"We don't have an overview…" | `overview=""`, `has_overview=0` | Dùng `tagline` nếu có, rồi `keywords`; nếu không có gì → bỏ đoạn Overview | Feature `has_overview` |
| Thiếu director | `directors=[]`, `has_director=0` | Bỏ mục Director | Feature khớp đạo diễn = 0; KB1 filter đạo diễn không bao giờ khớp phim này (trừ khi nới lỏng) |
| Thiếu cast | `cast=[]` | Bỏ mục Cast | Feature khớp diễn viên = 0 |
| Thiếu poster | `poster_path=null` | – | App dùng `assets/placeholder.png` |
| Thiếu country | `countries=["UNK"]` | Bỏ mục | Bộ lọc country: "UNK" **không qua** ở mức ràng buộc chặt, **qua** khi đã nới lỏng country |
| Thiếu year (title không có năm) | Lấy từ `release_date` TMDB; nếu vẫn thiếu → `year=-1` | – | Bộ lọc năm bỏ qua phim `year=-1` ở mức chặt |
| Genres: ML vs TMDB khác nhau | `genres` (canonical) = **genres ML** (nhất quán giữa ML-1M/100K, dùng cho filter & feature); `tmdb_genres` lưu phụ | Text dùng hợp (union, dedup) | Filter KB1 dùng `genres` |
| Tên có ký tự lạ (latin-1) | Chuẩn hóa Unicode NFC | – | – |

#### 2.1.5 Nhãn & trọng số phản hồi

| Rating | Nhãn `label` | `y_ui` | Trọng số tin cậy `w_ui` | Cạnh đồ thị (Nhánh 1) | Chuỗi đầu vào (Nhánh 2) | Target train/eval | Negative | Rocchio (Nhánh 3) |
|---|---|---|---|---|---|---|---|---|
| 5 | `pos` | 1 | **1.0** | ✔ (trọng số 1.0) | ✔ | ✔ | ✘ | $t^+$ (trọng số 1.0) |
| 4 | `pos` | 1 | **0.6** | ✔ (trọng số 0.6) | ✔ | ✔ | ✘ | $t^+$ (trọng số 0.6) |
| 3 | `neutral` | – | 0 | ✘ | ✔ (tín hiệu "đã xem") | ✘ | ✘ (không bao giờ lấy làm negative) | ✘ |
| 2 | `neg` | 0 | – | ✘ | ✔ | ✘ | **hard negative** | $t^-$ |
| 1 | `neg` | 0 | – | ✘ | ✔ | ✘ | **hard negative** | $t^-$ |

Chi tiết:
- `w_ui` là **hyper-parameter có cấu hình** (`weights: {5: 1.0, 4: 0.6}`); ablation: uniform (1,1).
- Trong loss tương phản Nhánh 1: mỗi positive lấy `N=64` negative = `p_hard=0.25` từ $N^-_u$ (rating ≤ 2 **trong fit**) + phần còn lại ngẫu nhiên từ item chưa tương tác (loại cả rating 3). User không có hard negative → toàn bộ ngẫu nhiên.
- Trong SASRec: **đầu vào** = mọi rating (1–5) theo thứ tự thời gian; **loss next-item chỉ tính tại vị trí mà item kế tiếp là positive** (mask loss các vị trí target rating ≤ 3). Tùy chọn: thêm `rating_embedding` (6 giá trị: pad,1..5) cộng vào item embedding đầu vào. Ablation: "all-implicit" (mọi rating là target) và "drop-3" (loại rating 3 khỏi chuỗi).
- **Mask đánh giá:** loại **mọi** phim user đã rated (bất kể rating) trước thời điểm cắt, vì MovieLens không có rating lặp.
- Tỷ lệ kỳ vọng ML-1M (xác nhận ở EDA): r=4,5 ≈ 57%; r=3 ≈ 26%; r≤2 ≈ 16%.

#### 2.1.6 Lọc nhiễu (k-core) – quyết định và tác động

| Quy tắc | Áp dụng | Lý do |
|---|---|---|
| **Không** lọc k-core theo item | – | Lọc item làm mất đúng phần long-tail cần đánh giá và tạo đánh giá lạc quan giả. Item ít tương tác vẫn có biểu diễn nhờ $t_i$. |
| User phải có **≥ 5 positive** (toàn bộ dữ liệu) | Cả 2 giao thức | LOO cần 3 positive cho meta/val/test + ≥ 2 positive để train. ML-1M user đã ≥ 20 rating nên chỉ mất rất ít user – **phải báo cáo số user bị loại**. |
| Không lọc theo rating ≤ 2 | – | Cần cho hard negative & $t^-$ |
| Catalog đánh giá | Mọi phim có ≥ 1 rating trong toàn dữ liệu (3,706 với ML-1M) | 177 phim chưa rating chỉ dùng demo KB4 (không có ground truth) |

**Tác động cần ghi trong báo cáo:** (i) không k-core → metric tuyệt đối thấp hơn các paper dùng 5-core/10-core; (ii) mọi user ML-1M đều ≥ 20 rating → cold-start user **phải mô phỏng** (mục 2.2.4); (iii) item ít tương tác trong tập fit sẽ thành "gần cold" ở test – được tách thành nhóm `cold` khi phân tích long-tail.

#### 2.1.7 Nhóm độ phổ biến Head / Mid / Tail (tính trên **fit** của stage đang đánh giá)

- `pop_i` = số **tương tác** (mọi rating) của item i trong `fit` (dùng số tương tác, không phải số positive, vì đây là độ phơi nhiễm).
- Sắp xếp giảm dần theo `pop_i` (tie-break `item_idx`), tính tỷ trọng tích lũy tương tác.
- **Head** = tập item nhỏ nhất chiếm **20%** tổng tương tác đầu; **Tail** = các item thuộc **20% tổng tương tác cuối**; **Mid** = còn lại (theo cách chia của Abdollahpouri et al., 2019). **Cold** = `pop_i = 0` trong fit (tách riêng).
- Lưu `pop_group` trong `item_stats.parquet` của từng stage. Kết quả long-tail ở test **luôn dùng nhóm của stage test**.
- Báo cáo kèm: số item mỗi nhóm, % tương tác, và độ nhạy với cách chia thay thế (top 10%/bottom 50% số item) ở phụ lục.

#### 2.1.8 Data quality gates (pytest `tests/test_data_*.py`)

| Gate | Điều kiện |
|---|---|
| G1 | Số dòng ratings ML-1M = 1,000,209 sau parse (trước lọc) |
| G2 | Không trùng `(user_idx, item_idx)` trong `interactions.parquet` |
| G3 | `item_idx` liên tục 1..N_items (0 = padding); `user_idx` liên tục 0..N_users−1 |
| G4 | Với mỗi stage: `max(fit.ts) < min(target.ts)` theo từng user (LOO) / `max(fit.ts) < T_cut ≤ min(target.ts)` (GTS) |
| G5 | Không cặp (u,i) nào của target xuất hiện trong fit cùng stage |
| G6 | Mọi item trong target có trong catalog đánh giá |
| G7 | `item_stats` stage s được tính đúng từ fit stage s (tính lại & so khớp) |
| G8 | Tỷ lệ map TMDB `confidence ≥ 0.85` ≥ 98% (ML-1M) |
| G9 | `item_content.npy` shape = (N_items+1, d), hàng 0 = 0, các hàng khác có chuẩn L2 = 1 ± 1e-4 |
| G10 | Cold users/items **không** xuất hiện trong bất kỳ `fit` nào của protocol `cold` |

---

### 2.2 Chiến lược chia dữ liệu chống rò rỉ

#### 2.2.1 Khái niệm thống nhất: Protocol × Stage

Mọi giao thức được biểu diễn bằng 3 **stage**, mỗi stage là một cặp `(fit, target)`:

| Stage | `fit` (dữ liệu được phép thấy) | `target` (nhãn) | Dùng để |
|---|---|---|---|
| `meta` | Quá khứ trước cửa sổ meta | Positive trong cửa sổ meta | (a) Tune hyper-param base models; (b) **sinh dữ liệu huấn luyện LightGBM** |
| `val` | Quá khứ trước cửa sổ val (= fit_meta ∪ cửa sổ meta) | Positive trong cửa sổ val | Chọn cấu hình fusion/reranker, ablation selection, early stopping toàn pipeline |
| `test` | Quá khứ trước cửa sổ test (= fit_val ∪ cửa sổ val) | Positive trong cửa sổ test | **Báo cáo cuối – chạy đúng một lần** |

Base models được **refit** ở mỗi stage với hyper-param đã chốt ở stage `meta` (số epoch cố định = epoch tốt nhất ở meta × hệ số tỷ lệ dữ liệu, hoặc đơn giản dùng đúng số epoch tốt nhất). Như vậy điểm số base model đưa vào reranker **luôn là out-of-sample** ở cả lúc train reranker (meta) lẫn lúc test.

#### 2.2.2 Giao thức A – Global Temporal Split (GTS) — *giao thức chính*

- Tính các mốc thời gian theo **phân vị số sự kiện** trên toàn bộ ratings (sau lọc user): `T1 = q70`, `T2 = q80`, `T3 = q90` của `timestamp`.
- Cửa sổ: `W_base=[min, T1)`, `W_meta=[T1, T2)`, `W_val=[T2, T3)`, `W_test=[T3, max]`. Các sự kiện cùng timestamp luôn rơi cùng phía (so sánh `ts < T`).

| Stage | fit | target |
|---|---|---|
| meta | sự kiện `ts < T1` | positive có `T1 ≤ ts < T2` |
| val | sự kiện `ts < T2` | positive có `T2 ≤ ts < T3` |
| test | sự kiện `ts < T3` | positive có `ts ≥ T3` |

- **User đánh giá ở stage s** = user có ≥ 1 positive trong cửa sổ target **và** ≥ 5 sự kiện trong fit (warm). User có target nhưng 0 sự kiện trong fit = **natural cold user** → lưu riêng `target_natural_cold.parquet`, đánh giá bằng router (Nhánh 3) và báo cáo riêng.
- **Target nhiều item:** mỗi user có tập $T_u$ (mọi positive trong cửa sổ). Báo cáo 2 biến thể:
  - `GTS-all` (KB2 – sở thích trong giai đoạn tới): metric trên toàn bộ $T_u$.
  - `GTS-next` (KB3 – phim kế tiếp): chỉ positive **đầu tiên** trong cửa sổ.
- **Input chuỗi ở test** = toàn bộ sự kiện của user trong fit (trước T3), không dùng sự kiện trong cửa sổ test làm input (tránh "thấy tương lai" giữa các target trong cùng cửa sổ).
- Lưu ý đặc thù ML-1M: phần lớn rating rơi vào năm 2000 → các cửa sổ cuối chứa ít user hơn và nghiêng về user "trung thành" lâu năm. **Bắt buộc báo cáo số user/target mỗi stage**; nếu `#test users < 500`, đổi mốc sang phân vị (60/75/87.5) và ghi rõ.
- Target item chưa từng xuất hiện trong fit (pop=0) được giữ lại, đếm và báo cáo tỷ lệ (đây là cold item tự nhiên).

#### 2.2.3 Giao thức B – Leave-One-Out mở rộng (LOO-3)

Với mỗi user, gọi $p_1, \dots, p_m$ là các positive theo thứ tự `seq_pos` (m ≥ 5):

| Stage | target | fit (của user đó) |
|---|---|---|
| meta | $p_{m-2}$ | mọi sự kiện có `seq_pos <` seq_pos($p_{m-2}$) |
| val | $p_{m-1}$ | mọi sự kiện có `seq_pos <` seq_pos($p_{m-1}$) |
| test | $p_m$ | mọi sự kiện có `seq_pos <` seq_pos($p_m$) |

- `fit` của stage = hợp các fit theo user. Sự kiện sau $p_m$ (non-positive) bị bỏ.
- Đây là cách LOO chuẩn trong văn liệu sequential (SASRec/CoSeRec), dùng để: so sánh với văn liệu, đánh giá KB3, kiểm tra chéo kết luận của GTS.
- **Hạn chế cần nêu:** rò rỉ thời gian toàn cục (fit của user B có thể chứa sự kiện sau test của user A) → popularity/co-occurrence "biết tương lai". Đây là lý do GTS là giao thức chính.
- Chế độ rút gọn (nếu thiếu thời gian): không refit, dùng model của stage `val` cho test với input chuỗi có thêm $p_{m-1}$ (chuẩn RecBole). Phải ghi rõ trong báo cáo nếu dùng.

#### 2.2.4 Giao thức C – Cold-start (user-disjoint & item-disjoint)

Một bộ dữ liệu riêng `protocol=cold`, train **một lần**:

1. **Chọn cold items `I_cold`** (10% catalog đánh giá, ≈ 370 phim ML-1M): lấy ngẫu nhiên có phân tầng theo 5 phân vị popularity, chỉ trong các item có ≥ 5 positive (để có ground truth). Seed cố định.
2. **Chọn cold users `U_cold`** (10% user, ≈ 600): ngẫu nhiên phân tầng theo 4 phân vị `n_u`.
3. `fit` = toàn bộ sự kiện **trừ** mọi sự kiện của `U_cold` và mọi sự kiện với `I_cold`. (Không chia theo thời gian ở đây – mục tiêu là đo khả năng tổng quát hóa sang thực thể chưa thấy.) Tách thêm 10% user warm làm `val_warm` LOO cho early stopping.
4. **Đánh giá cold-item (KB4):** cặp `(u ∈ warm users, i ∈ I_cold, rating ≥ 4)`. Xếp hạng **chỉ trong tập I_cold** (chuẩn DropoutNet/CLCRec) → Recall@K, NDCG@K trên tập cold; bổ sung biến thể "mixed" (I_cold ∪ warm items chưa xem) để xem phim mới có chen được vào danh sách không.
5. **Đánh giá cold-user (KB1 mô phỏng):** với mỗi u ∈ U_cold, sắp chuỗi theo thời gian:
   - `onboarding` = 5 positive đầu tiên → sinh "lựa chọn khai báo": top-3 genres phổ biến nhất trong 5 phim này (+ đạo diễn xuất hiện ≥ 2 lần nếu có). **5 phim này không được đưa vào target.**
   - Kịch bản `n_obs ∈ {0, 1, 3, 5}`: lộ `n_obs` sự kiện đầu tiên (kể cả neutral/neg) làm lịch sử; `n_obs=0` chỉ dùng lựa chọn khai báo ($q = q_0$).
   - `target` = các positive **sau** onboarding, giới hạn 20 positive tiếp theo (tránh user nhiều rating chi phối).
   - Hạn chế cần nêu: khai báo được suy ra từ hành vi thật → lạc quan hơn người dùng thật.
6. Tùy chọn `U_cold × I_cold` (cả hai lạnh) – chỉ báo cáo phụ lục.

#### 2.2.5 Huấn luyện LightGBM reranker không rò rỉ

```
GTS:   |──── W_base ────|─ W_meta ─|─ W_val ─|─ W_test ─|
Stage meta:  base models fit trên W_base  → candidates+features cho user có target ở W_meta
             → LightGBM.train  (nhóm theo user, split 85/15 theo user để early-stop)
Stage val:   base models REFIT trên W_base∪W_meta (cùng hyper-param) → features cho W_val
             → đánh giá pipeline, chọn K_cand, feature set, so LGBM vs Linear vs RRF
             (LightGBM KHÔNG train lại ở đây)
Stage test:  base models REFIT trên ≤ T3 → features cho W_test → LightGBM (đã train ở meta) → metric cuối
```

Quy tắc:
- **Feature của stage s chỉ dùng `fit_s` và artifact train trên `fit_s`** (bao gồm popularity, co-occurrence, user stats, Rocchio profile, $e_u$).
- **Nhãn** cho ứng viên `(u,i)` ở stage s: `label = 1` nếu i ∈ $T_u^{(s)}$; `gain = 2 nếu rating=5, 1 nếu rating=4, 0 còn lại` (LambdaRank hỗ trợ graded relevance).
- Ứng viên rating 3/≤2 trong cửa sổ target có `gain=0` (không loại bỏ, để reranker học phân biệt).
- User không có positive nào trong tập ứng viên → **bỏ khỏi dữ liệu train LightGBM** (không có tín hiệu học) nhưng **vẫn tính vào metric** (tính là miss). Báo cáo `candidate recall@union`.
- Có thể tăng dữ liệu train reranker bằng **"history truncation"**: nhân bản 30% user meta với lịch sử cắt còn n ∈ {3,5,10} sự kiện gần nhất (tính lại feature) → giúp reranker học hành vi user ít lịch sử.
- Với LOO-3: cấu trúc giống hệt (meta = $p_{m-2}$, …), chỉ khác cách cắt fit.
- Hyper-param LightGBM tune bằng Optuna (≤ 30 trial) trên **holdout 15% user của meta**, không bao giờ trên test.

**Phương án dự phòng (nếu thiếu GPU/thời gian refit):** gộp stage val vào meta: train LightGBM bằng group K-fold (5 fold theo user) trên meta, chọn cấu hình bằng CV; chỉ refit một lần cho test.

#### 2.2.6 Quy tắc tính thống kê phụ trợ theo split

| Thống kê | Tính từ | Phạm vi | Ghi chú |
|---|---|---|---|
| Metadata, item text | `items.parquet` | Toàn cục | Tĩnh, không dùng tương tác |
| Content embedding $t_i$ | item text | Toàn cục | Mô hình encoder pretrained đóng băng; **không fine-tune trên tương tác** (nếu fine-tune → phải theo stage) |
| Centroid thực thể (genre/director/actor) cho $q_0$ | $t_i$ + metadata | Toàn cục | Không dùng tương tác |
| Popularity `pop_i`, `pop_pos_i`, `recent_pop_30d` (30 ngày cuối của fit), `mean_rating_i` | `fit_s` | Stage | `recent_pop` tính tương đối với `max(fit_s.ts)` |
| Head/Mid/Tail | `fit_s` | Stage | Mục 2.1.7 |
| Ma trận kề đồ thị $\hat{A}$ | cạnh positive của `fit_s` | Stage | Chuẩn hóa đối xứng $D^{-1/2} A D^{-1/2}$ |
| Co-occurrence item–item | chuỗi trong `fit_s` | Stage | Đếm cặp trong cửa sổ trượt 5 trong chuỗi positive mỗi user; chuẩn hóa $c_{ij}/\sqrt{c_i c_j}$ |
| Láng giềng CoSeRec (top-20) | $\lambda\cos(t_i,t_j) + (1-\lambda)\,\text{cooc}_{ij}$, λ=0.5 | Stage | Item chưa có cooc → λ=1 (chỉ nội dung) |
| Hard negatives $N^-_u$ | rating ≤ 2 trong `fit_s` | Stage | |
| User stats (`n_u`, `n_pos`, mean rating, genre entropy, last_ts) | `fit_s` | Stage | |
| Rocchio $t^+_u$, $t^-_u$ | `fit_s` | Stage | |
| Độ dài chuỗi, `max_len` | `fit_s` | Stage | `max_len=200` cố định cho ML-1M (median n_u ≈ 96); ML-100K `max_len=50` |
| Chuẩn hóa feature (z-score cho Linear fusion) | Dữ liệu meta | Stage meta, áp nguyên cho val/test | Không fit scaler trên test |

---

### 2.3 Schema chi tiết các tệp dữ liệu

#### 2.3.1 Cây thư mục dữ liệu

```
data/
├── raw/                                  # bất biến, KHÔNG commit (trừ README tải)
│   ├── ml-1m/{ratings.dat,movies.dat,users.dat}
│   ├── ml-100k/{u.data,u.item,u.user,u.genre,u.occupation}
│   ├── ml-latest/{links.csv,movies.csv}
│   └── tmdb/
│       ├── movie/{tmdb_id}.json          # cache response /movie (append credits,keywords,release_dates)
│       ├── movie_vi/{tmdb_id}.json       # overview tiếng Việt (chỉ hiển thị)
│       └── search/{ds}_{movie_id}.json   # cache response search (T3)
├── interim/{ds}/                         # ds ∈ {ml-1m, ml-100k}
│   ├── movies_ml.parquet
│   ├── users_ml.parquet
│   ├── ratings_clean.parquet
│   ├── tmdb_mapping.parquet
│   ├── mapping_review.csv                # COMMIT (điền tay)
│   └── tmdb_flat.parquet
└── processed/{ds}/
    ├── items.parquet
    ├── users.parquet
    ├── interactions.parquet
    ├── item_text.parquet
    ├── embeddings/
    │   ├── item_content_{encoder}.npy
    │   ├── item_content_{encoder}.meta.json
    │   ├── entity_centroids_{encoder}.npy
    │   └── entity_index.parquet
    ├── lookup/
    │   ├── entity_vocab.json             # autocomplete KB1
    │   └── item_evidence.parquet         # thông tin cho explanation
    └── splits/{protocol}/                # protocol ∈ {gts, loo, cold}
        ├── split_meta.json
        └── {stage}/                      # stage ∈ {meta, val, test} (cold: chỉ "test")
            ├── fit.parquet
            ├── target.parquet
            ├── exclude.parquet
            ├── seq_train.parquet
            ├── seq_eval.parquet
            ├── graph_edges.parquet
            ├── item_stats.parquet
            ├── user_stats.parquet
            ├── item_neighbors.npz
            └── manifest.json
        (cold/) thêm: cold_items.parquet, cold_users.parquet, target_cold_item.parquet, target_cold_user.parquet
artifacts/
├── models/{model}/{protocol}/{stage}/{model.pt|model.npz, config.yaml, train_log.csv}
├── topk/{model}/{protocol}_{stage}.parquet
├── scores/{model}/{protocol}_{stage}_cand.parquet
├── reranker/{protocol}/{features_{stage}.parquet, lgbm.txt, feature_importance.csv}
├── explanations/{protocol}_test_top10.jsonl
├── metrics/{exp_id}/{summary.json, per_user.parquet}
└── results/{main_table.csv, ablation_table.csv, significance.csv}
```

#### 2.3.2 `data/interim/` 

**`movies_ml.parquet`** – parse thô MovieLens

| Cột | dtype | Ý nghĩa / ví dụ / ràng buộc |
|---|---|---|
| `movie_id` | int32 | ID gốc MovieLens; PK |
| `title_raw` | string | `"Matrix, The (1999)"` |
| `title_clean` | string | `"The Matrix"` |
| `title_alt` | string (nullable) | tên trong ngoặc phụ, `"La Cité des enfants perdus"` |
| `year` | int16 | 1999; −1 nếu không có |
| `genres_ml` | list<string> | `["Action","Sci-Fi","Thriller"]`; ⊂ 18 genre |

**`users_ml.parquet`**

| Cột | dtype | Ý nghĩa |
|---|---|---|
| `user_id` | int32 | ID gốc, PK |
| `gender` | category | `M`/`F` |
| `age_group` | int8 | 1,18,25,35,45,50,56 (ML-1M); ML-100K: tuổi thật → bin về cùng mã |
| `occupation` | int8 | 0–20 (ML-1M); ML-100K map chuỗi → mã |
| `zip` | string | chỉ lưu, không dùng |

**`ratings_clean.parquet`**

| Cột | dtype | Ý nghĩa |
|---|---|---|
| `user_id` | int32 | |
| `movie_id` | int32 | |
| `rating` | int8 | 1–5 |
| `ts` | int64 | Unix giây |
| `same_ts_group` | int16 | số rating của user cùng giây (EDA) |

**`tmdb_mapping.parquet`**

| Cột | dtype | Ý nghĩa / ràng buộc |
|---|---|---|
| `movie_id` | int32 | PK |
| `imdb_id` | string (nullable) | `"tt0133093"` |
| `tmdb_id` | int32 (nullable) | 603 |
| `map_method` | category | `links` \| `title_year` \| `imdb_find` \| `search` \| `manual` \| `none` |
| `map_confidence` | float32 | [0,1]; `none` → 0 |
| `title_fuzzy` | float32 | 0–100, điểm rapidfuzz |
| `year_diff` | int16 | \|year_ML − year_TMDB\| |
| `needs_review` | bool | |

**`tmdb_flat.parquet`**

| Cột | dtype | Ý nghĩa |
|---|---|---|
| `tmdb_id` | int32 | PK |
| `tmdb_title`, `original_title` | string | |
| `overview` | string | "" nếu thiếu |
| `overview_vi` | string | chỉ hiển thị |
| `tagline` | string | |
| `tmdb_genres` | list<string> | |
| `keywords` | list<string> | tối đa 20 |
| `directors` | list<string> | crew job=="Director" |
| `director_ids` | list<int32> | TMDB person id (khử trùng tên) |
| `cast` | list<string> | top-5 theo `order` |
| `cast_ids` | list<int32> | |
| `countries` | list<string> | ISO-3166-1, `["US"]` |
| `original_language` | string | `"en"` |
| `runtime` | int16 | phút; −1 nếu thiếu |
| `release_date` | date | |
| `poster_path` | string (nullable) | `"/f89U3ADr1oiB1s9GkdPOEpXUk5H.jpg"` |
| `display_vote_average`, `display_vote_count`, `display_popularity` | float32 | **CHỈ HIỂN THỊ – cấm dùng trong model** |
| `fetched_at` | timestamp | |

#### 2.3.3 `data/processed/{ds}/` – bảng lõi

**`items.parquet`** – metadata phim đã enrich (1 dòng/phim catalog, kể cả phim chưa có rating)

| Cột | dtype | Ý nghĩa / ví dụ / ràng buộc |
|---|---|---|
| `item_idx` | int32 | **1..N** (0 = padding), sinh theo `movie_id` tăng dần; PK |
| `movie_id` | int32 | ID MovieLens gốc; unique |
| `tmdb_id` | int32 (nullable) | |
| `title` | string | `"The Matrix"` |
| `year` | int16 | |
| `genres` | list<string> | canonical (ML) |
| `genre_mask` | int32 | bitmask 18 genre (lọc nhanh) |
| `tmdb_genres`, `keywords`, `directors`, `director_ids`, `cast`, `cast_ids`, `countries`, `original_language`, `runtime`, `overview`, `overview_vi`, `poster_path` | như `tmdb_flat` | |
| `has_tmdb`, `has_overview`, `has_director`, `has_cast`, `has_poster` | bool | cờ chất lượng |
| `meta_source` | category | `tmdb` \| `ml_only` |
| `in_eval_catalog` | bool | có ≥ 1 rating trong toàn dữ liệu |
| `n_ratings_total` | int32 | **chỉ cho EDA**, cấm dùng làm feature (dùng `item_stats` theo stage) |

**`users.parquet`**

| Cột | dtype | Ý nghĩa |
|---|---|---|
| `user_idx` | int32 | 0..U−1, PK |
| `user_id` | int32 | gốc |
| `gender`, `age_group`, `occupation` | category/int8 | demographic (feature tùy chọn) |
| `n_ratings_total`, `n_pos_total` | int32 | EDA & lọc ≥5 positive |
| `kept` | bool | qua bộ lọc |

**`interactions.parquet`** – mọi sự kiện sau lọc (nguồn cho mọi split)

| Cột | dtype | Ý nghĩa / ràng buộc |
|---|---|---|
| `user_idx` | int32 | FK |
| `item_idx` | int32 | FK, ≥ 1 |
| `rating` | int8 | 1–5 |
| `ts` | int64 | Unix giây |
| `seq_pos` | int32 | thứ tự trong chuỗi user, sort `(ts, movie_id)` |
| `label` | category | `pos` \| `neutral` \| `neg` |
| `y` | int8 | 1 (pos), 0 (neg), −1 (neutral) |
| `w` | float32 | 1.0 / 0.6 / 0 theo config |
| `gain` | int8 | 2 (r=5), 1 (r=4), 0 |
| `pos_rank_from_end` | int32 | với positive: 1 = positive cuối cùng của user (để cắt LOO); null với non-positive |

**`item_text.parquet`**

| Cột | dtype | Ý nghĩa |
|---|---|---|
| `item_idx` | int32 | PK |
| `text` | string | Template (mục 2.4) |
| `text_fields` | list<string> | các trường có mặt `["title","genres","director","cast","keywords","overview"]` |
| `n_tokens` | int32 | theo tokenizer encoder; cảnh báo nếu > 512 |
| `text_sha1` | string | phát hiện thay đổi để encode lại |

**`embeddings/item_content_{encoder}.npy`** – `float32`, shape `(N+1, d)`; hàng `item_idx`; hàng 0 = vector 0; L2-normalized. `d=1024` với `bge-m3`. Kèm `.meta.json`:

```json
{"encoder": "BAAI/bge-m3", "dim": 1024, "max_length": 512, "normalize": true,
 "pooling": "cls(dense)", "text_template_version": "v1", "n_items": 3883,
 "created_at": "...", "sha256": "..."}
```

**`embeddings/entity_index.parquet` + `entity_centroids_{encoder}.npy`**

| Cột | dtype | Ý nghĩa |
|---|---|---|
| `entity_row` | int32 | hàng trong `.npy` |
| `entity_type` | category | `genre` \| `director` \| `actor` \| `country` \| `keyword` |
| `entity_key` | string | `"director:525"` (TMDB person id) hoặc `"genre:Sci-Fi"` |
| `display_name` | string | `"Christopher Nolan"` |
| `n_items` | int32 | số phim chứa thực thể (catalog); chỉ giữ thực thể có ≥ 2 phim (genre: mọi) |
| `centroid_method` | category | `item_mean` \| `name_encode` (fallback) |

`.npy`: `float32 (n_entities, d)`, L2-normalized.

**`lookup/entity_vocab.json`** – autocomplete KB1: `{"genres":[...], "directors":[{"key":"director:525","name":"Christopher Nolan","n_items":3}], "actors":[...], "countries":[{"code":"US","name":"United States"}], "year_range":[1919,2000]}`

**`lookup/item_evidence.parquet`** – dữ kiện được phép nói trong giải thích

| Cột | dtype | Ý nghĩa |
|---|---|---|
| `item_idx` | int32 | PK |
| `title`, `year` | string, int16 | |
| `genres`, `directors`, `cast`, `countries`, `keywords` | list<string> | chỉ những gì có thật trong metadata |
| `overview_short` | string | ≤ 300 ký tự (cắt theo câu) |

#### 2.3.4 `splits/{protocol}/`

**`split_meta.json`**

```json
{"protocol": "gts", "dataset": "ml-1m", "seed": 2026,
 "cutoffs": {"T1": 975000000, "T2": 976500000, "T3": 978000000},
 "quantiles": [0.7, 0.8, 0.9], "min_pos_per_user": 5,
 "label_weights": {"5": 1.0, "4": 0.6}, "max_len": 200,
 "stats": {"meta": {"n_fit": 0, "n_target_users": 0, "n_targets": 0, "n_natural_cold_users": 0}}}
```
(giá trị cutoff ở đây chỉ là ví dụ minh họa – được tính ra khi chạy)

**`{stage}/fit.parquet`** – cùng schema `interactions.parquet` (subset). Ràng buộc G4, G5.

**`{stage}/target.parquet`**

| Cột | dtype | Ý nghĩa |
|---|---|---|
| `user_idx` | int32 | |
| `item_idx` | int32 | |
| `rating` | int8 | 4 hoặc 5 |
| `gain` | int8 | 1/2 |
| `ts` | int64 | |
| `is_first_in_window` | bool | dùng cho `GTS-next`; luôn True với LOO |
| `target_pop_group` | category | `head/mid/tail/cold` theo `item_stats` của stage |
| `user_type` | category | `warm` \| `natural_cold` (GTS) |

**`{stage}/exclude.parquet`** – mask khi xếp hạng

| Cột | dtype | Ý nghĩa |
|---|---|---|
| `user_idx` | int32 | PK |
| `items` | list<int32> | mọi item user đã rated trong `fit` (mọi rating) |

**`{stage}/seq_train.parquet`** – cho SASRec/GRU4Rec (chuỗi đầy đủ từ fit, model tự cắt cửa sổ)

| Cột | dtype | Ý nghĩa |
|---|---|---|
| `user_idx` | int32 | PK |
| `item_seq` | list<int32> | theo thời gian, **không pad**, tối đa `max_len+1` phần tử cuối |
| `rating_seq` | list<int8> | song song |
| `ts_seq` | list<int64> | song song |
| `loss_mask` | list<int8> | 1 nếu phần tử đó là positive (được làm target) |
| `seq_len` | int16 | |

DataLoader sinh: `input = item_seq[:-1]`, `target = item_seq[1:]`, `target_mask = loss_mask[1:]`; **left-pad** bằng 0 tới `max_len`; attention mask causal + padding mask (`input != 0`).

**`{stage}/seq_eval.parquet`** – input cố định cho suy luận

| Cột | dtype | Ý nghĩa |
|---|---|---|
| `user_idx` | int32 | PK, chỉ user có target |
| `input_seq` | fixed list<int32>[max_len] | left-padded 0 |
| `input_rating` | fixed list<int8>[max_len] | 0 ở padding |
| `input_len` | int16 | độ dài thật (≤ max_len) |
| `last_ts` | int64 | |

**`{stage}/graph_edges.parquet`** – đồ thị LightGCN (chỉ positive trong fit)

| Cột | dtype | Ý nghĩa |
|---|---|---|
| `user_idx` | int32 | |
| `item_idx` | int32 | |
| `w` | float32 | 1.0 / 0.6 (dùng cho loss; adjacency nhị phân mặc định, tùy chọn có trọng số) |

**`{stage}/item_stats.parquet`**

| Cột | dtype | Ý nghĩa |
|---|---|---|
| `item_idx` | int32 | PK (mọi item catalog, kể cả pop=0) |
| `pop` | int32 | số tương tác trong fit |
| `pop_pos` | int32 | số positive |
| `log_pop` | float32 | `log1p(pop)` |
| `recent_pop_30d` | int32 | tương tác trong 30 ngày cuối fit |
| `mean_rating` | float32 | NaN nếu pop=0 |
| `pop_rank` | int32 | 1 = phổ biến nhất |
| `pop_group` | category | `head/mid/tail/cold` |
| `first_ts_in_fit` | int64 | NaN nếu pop=0 |

**`{stage}/user_stats.parquet`**

| Cột | dtype | Ý nghĩa |
|---|---|---|
| `user_idx` | int32 | PK |
| `n_u`, `n_pos`, `n_neutral`, `n_neg` | int32 | trong fit |
| `log_n_u` | float32 | `ln(1+n_u)` |
| `mean_rating`, `std_rating` | float32 | |
| `genre_entropy` | float32 | entropy phân bố genre của positive |
| `tail_ratio` | float32 | tỷ lệ positive thuộc tail (độ "thích phim lạ") |
| `last_ts`, `first_ts` | int64 | |

**`{stage}/item_neighbors.npz`** – `nbr_idx: int32 (N+1, 20)`, `nbr_sim: float32 (N+1, 20)`, `cooc_csr` (scipy CSR, item×item, chuẩn hóa) – dùng cho CoSeRec Substitute/Insert và feature cooc.

**`{stage}/manifest.json`** – `{n_rows per file, sha256 per file, created_at, git_commit, config_hash}`.

**`cold/`** thêm:

| Tệp | Cột chính |
|---|---|
| `cold_items.parquet` | `item_idx int32`, `pop_stratum int8` |
| `cold_users.parquet` | `user_idx int32`, `onboarding_items list<int32>`, `declared_genres list<string>`, `declared_directors list<string>`, `n_u_stratum int8` |
| `target_cold_item.parquet` | `user_idx, item_idx, rating, gain` (u warm, i ∈ I_cold) |
| `target_cold_user.parquet` | `user_idx, item_idx, rating, gain, rank_after_onboarding int16` |
| `cold_user_history.parquet` | `user_idx, n_obs int8, history_items list<int32>, history_ratings list<int8>` |

#### 2.3.5 Artifact mô hình, reranker, giải thích, đánh giá (contract giữa các module)

**`artifacts/topk/{model}/{protocol}_{stage}.parquet`** – **contract chung, mọi model phải xuất**

| Cột | dtype | Ý nghĩa |
|---|---|---|
| `user_idx` | int32 | PK |
| `items` | fixed list<int32>[100] | top-100 đã mask `exclude` |
| `scores` | fixed list<float32>[100] | giảm dần |

**`artifacts/scores/{model}/{protocol}_{stage}_cand.parquet`** – điểm của mỗi nhánh trên **union candidates**

| Cột | dtype | Ý nghĩa |
|---|---|---|
| `user_idx`, `item_idx` | int32 | |
| `score` | float32 | điểm thô |
| `rank_full` | int32 | hạng của item trong full ranking của nhánh (1 = cao nhất) |

**`artifacts/reranker/{protocol}/features_{stage}.parquet`**

| Nhóm | Cột | dtype | Mô tả |
|---|---|---|---|
| Khóa | `user_idx`, `item_idx` | int32 | `qid = user_idx` (sort theo user) |
| Nhãn | `label` int8, `gain` int8 | | chỉ có ở meta/val/test (test chỉ dùng để chấm) |
| Nhánh | `s_lgcn`, `r_lgcn`, `s_seq`, `r_seq`, `s_cont`, `r_cont` | float32 / int32 | điểm & hạng 3 nhánh |
| Nguồn | `src_lgcn`, `src_seq`, `src_cont`, `n_src` | int8 | có trong top-M của nhánh nào |
| Item | `log_pop`, `recent_pop_30d`, `mean_rating_i`, `pop_group`, `year`, `item_age_at_cut`, `has_overview`, `n_genres` | | từ `item_stats` stage + metadata |
| User | `log_n_u`, `mean_rating_u`, `genre_entropy`, `tail_ratio`, `days_since_last` | | từ `user_stats` stage |
| User–item | `cos_last1`, `cos_max_last5`, `cos_mean_pos`, `genre_jaccard`, `director_match`, `cast_match`, `cooc_last5` | float32/int8 | dựa trên lịch sử trong fit |
| Demographic (tùy chọn) | `gender`, `age_group`, `occupation` | category | |

**`artifacts/explanations/{protocol}_test_top10.jsonl`** – mỗi dòng:

```json
{"user_idx": 12, "item_idx": 2571, "rank": 1,
 "evidence": {"anchor_items": [{"item_idx": 1240, "title": "The Terminator", "user_rating": 5}],
              "shared_genres": ["Action","Sci-Fi"], "shared_directors": [], "shared_cast": [],
              "branch_top": "seq", "is_tail": false},
 "llm_output": {"reason_type": "similar_to_recent", "anchor_item_ids": [1240],
                "attributes": ["Action","Sci-Fi"],
                "text": "Vì bạn vừa chấm 5 sao The Terminator, The Matrix cùng dòng hành động – khoa học viễn tưởng có thể hợp gu bạn."},
 "validator": {"passed": true, "errors": []},
 "final_text": "...", "source": "llm", "latency_ms": 820, "model": "Qwen2.5-1.5B-Instruct-Q4_K_M"}
```
`source ∈ {llm, template}`; `reason_type ∈ {similar_to_recent, same_director, same_cast, genre_profile, popular_in_taste, new_release_content}`.

**`artifacts/metrics/{exp_id}/summary.json`**

```json
{"exp_id": "gts_test_full_lgbm_seed2026", "model": "full_lgbm", "protocol": "gts", "stage": "test",
 "variant": "all", "seed": 2026, "n_users": 0,
 "metrics": {"Recall@10": 0, "Recall@20": 0, "NDCG@10": 0, "NDCG@20": 0, "MRR@10": 0,
             "Precision@10": 0, "MAP@10": 0, "Coverage@10": 0, "APLT@10": 0, "Gini@10": 0,
             "Recall@20_head": 0, "Recall@20_mid": 0, "Recall@20_tail": 0, "Recall@20_cold": 0},
 "config_hash": "...", "git_commit": "..."}
```

**`artifacts/metrics/{exp_id}/per_user.parquet`** – `user_idx int32, n_targets int16, Recall@10, Recall@20, NDCG@10, NDCG@20, MRR@10 (float32)` – đầu vào kiểm định thống kê.

---

### 2.4 Content embedding $t_i$ – đặc tả

- **Template v1** (tiếng Anh, vì overview TMDB tiếng Anh đầy đủ nhất; BGE-M3 đa ngôn ngữ nên truy vấn tiếng Việt trong app vẫn dùng được):
  ```
  Title: {title} ({year}). Genres: {genres ∪ tmdb_genres}. Director: {directors}.
  Cast: {cast top-5}. Country: {countries}. Keywords: {keywords top-10}. Overview: {overview}
  ```
  Bỏ mục nào rỗng. Cắt `max_length=512` token (overview thường < 200 token).
- **Encoder:** `BAAI/bge-m3` (dense, 1024-d) qua `FlagEmbedding` hoặc `sentence-transformers`; batch 32, fp16 GPU (~4k phim → < 2 phút; CPU vẫn được). L2-normalize.
- **Baseline encoder cho ablation:** `all-MiniLM-L6-v2` (384-d) và TF-IDF(+SVD 256-d).
- **Ablation trường text:** `T+G` (title+genres) vs `T+G+D+C` vs full.
- Encoder đóng băng; Nhánh 1/2 học phép chiếu $f_\theta$ (MLP 1024→256→64) riêng.

---

## Phần 3: Lộ trình triển khai theo phase

> Gợi ý cho học kỳ ~14 tuần; điều chỉnh theo hạn nộp thực tế. "DoD" = Definition of Done.

| Phase | Tuần | Mục tiêu | Đầu việc chính | Deliverable | DoD |
|---|---|---|---|---|---|
| **0 – Setup & EDA** | 1 | Môi trường thống nhất, hiểu dữ liệu | Repo + `uv`/conda lock, pre-commit (ruff), CI pytest; tải raw; EDA: phân bố rating, n_u, pop (long-tail), timestamp theo tháng, tỷ lệ cùng-giây, độ thưa | `reports/eda_ml1m.md`, notebook `00_eda.ipynb`, `environment.lock` | 3 người chạy `make setup && make test` thành công; số liệu G1 khớp |
| **1 – Data pipeline** | 2–3 | Toàn bộ Phần 2 | Parse/clean; mapping TMDB 5 tầng + review tay; flatten; items/interactions; item text + BGE-M3; centroid thực thể; split GTS/LOO/cold + stats theo stage; data gates | Toàn bộ `data/processed/{ml-100k,ml-1m}`, `tmdb_flat.parquet` chốt trên Drive | `make data DS=ml-1m` chạy end-to-end < 30 phút (không tính fetch); G1–G10 pass; tỷ lệ map ≥ 98% |
| **2 – Evaluator & baselines** | 3–5 | Thước đo chung + mốc so sánh | Evaluator full-ranking (vectorized, đọc `topk`); MostPop, ItemKNN, EASE^R, BPR-MF, LightGCN(ID), GRU4Rec, SASRec, TF-IDF-KNN, BGE-KNN; tune trên `meta` | `artifacts/topk/*`, `results/baselines_{gts,loo}.csv` | Kết quả SASRec/LightGCN trên LOO ML-1M cùng bậc độ lớn với văn liệu full-ranking; unit test metric với ví dụ tay |
| **3a – Nhánh 1** | 5–7 | CA-LightGCN | $e^{ID}+f_\theta(t)$, ID-dropout, weighted sampled-softmax + hard neg; `score(u, items)`, fold-in | `src/models/lightgcn_ca.py`, topk 3 stage | ≥ LightGCN(ID) trên val NDCG@20 hoặc phân tích lý do; cold-item Recall@20 > ngẫu nhiên rõ rệt |
| **3b – Nhánh 2** | 5–8 | SASRec + CoSeRec-lite | Content-aware item emb, rating emb, loss mask; 5 augment; InfoNCE; tùy chọn gate với $e_u$ | `src/models/sasrec_cl.py` | ≥ SASRec thường trên val (LOO) hoặc ablation giải thích được |
| **3c – Nhánh 3** | 5–7 | Cold-start/nội dung | Bộ lọc ràng buộc + nới lỏng có thứ tự; Rocchio; popularity prior λ; API `recommend_cold(prefs, filters, history)` | `src/models/content_rocchio.py`, kết quả protocol cold | Cold-user n_obs=0 vượt MostPop-theo-genre; luôn trả đủ K kết quả (test với bộ lọc rỗng) |
| **4 – Fusion & reranking** | 9–10 | Hợp nhất | Candidate union + recall; feature builder theo stage; LightGBM LambdaRank + Optuna; Linear, Gated-Linear, RRF; router | `features_*.parquet`, `lgbm.txt`, `results/fusion_val.csv` | Candidate recall@union đo được; LightGBM > nhánh tốt nhất trên val (nếu không → báo cáo trung thực và dùng Linear) |
| **5 – LLM explanation** | 10–11 | Giải thích bám dữ liệu | Evidence extractor; prompt + JSON schema; llama.cpp/vLLM grammar; validator; template; batch sinh cho demo | `src/explain/*`, `explanations/*.jsonl` | Validator pass ≥ 90%; 0 thực thể ngoài evidence sau validator; latency p95 < 3s (hoặc precompute) |
| **6 – Test, ablation & demo** | 11–14 | Kết quả cuối + sản phẩm | Chạy test 1 lần × 5 seed; ablation; Wilcoxon + Holm; human eval giải thích (50 mẫu); Streamlit 4 tab KB1–KB4; báo cáo & slide | `results/*.csv`, `app/`, báo cáo PDF | Mọi bảng tái lập bằng `make results`; demo chạy offline trên laptop |

Mốc kiểm soát (gate): cuối tuần 3 – **đóng băng schema dữ liệu** (sau đó chỉ thêm cột, không đổi tên); cuối tuần 8 – **feature freeze** các nhánh; tuần 12 – **chạy test duy nhất**.

---

## Phần 4: Thực nghiệm, baseline & ablation

### 4.1 Danh sách baseline chốt

| Nhóm | Bắt buộc | Tùy chọn | Ghi chú |
|---|---|---|---|
| Heuristic | MostPop, RecentPop (30 ngày cuối fit) | Genre-Pop (cho cold-user) | RecentPop rất mạnh trên GTS – bắt buộc để tránh kết luận ảo |
| CF / Graph | ItemKNN (cosine, k tune), **EASE^R** `[A]`, BPR-MF, LightGCN (ID-only) | NeuMF, UserKNN | EASE thay NeuMF/UserKNN: mạnh, nghiệm đóng, 3.7k item → ma trận 3.7k² dễ |
| Sequential | GRU4Rec, SASRec | BERT4Rec | SASRec = điểm xuất phát của Nhánh 2 |
| Content | TF-IDF content-KNN, BGE content-KNN (profile = mean $t^+$) | – | BGE-KNN ≈ Nhánh 3 không Rocchio/filter |
| Cold-item | Random, Content-KNN, LightGCN(ID) với $e^{ID}$=0 | DropoutNet | |

Triển khai: tự viết (PyTorch/NumPy) MostPop, ItemKNN, EASE, BPR-MF, LightGCN, SASRec, GRU4Rec – vì Nhánh 1/2 kế thừa trực tiếp và cần dùng chung data loader/split. RecBole chỉ dùng để **đối chiếu** SASRec/LightGCN trên LOO (nếu cài được), không làm nguồn kết quả chính.

### 4.2 Quy trình đánh giá chuẩn hóa

- **Full ranking** trên catalog đánh giá (mọi item `in_eval_catalog`), mask `exclude.parquet` của stage. Không sampled metric.
- Metric: Recall@{10,20}, NDCG@{10,20} (gain nhị phân cho metric chính; graded gain báo cáo phụ), MRR@10, Precision@10, MAP@10; Coverage@10 (tỷ lệ catalog xuất hiện trong top-10 của ít nhất 1 user), APLT@10 (tỷ lệ tail trong danh sách), Gini@10; Recall@20 theo `target_pop_group`.
- **Công thức nhiều target** (GTS-all): Recall@K = |hit| / min(K, |T_u|) (tránh phạt user có nhiều target), NDCG@K với IDCG trên min(K,|T_u|). Ghi rõ công thức trong báo cáo.
- **Model selection** chỉ dựa vào `val` (NDCG@20). Test chạy **một lần** cho cấu hình chốt, **5 seed** (seed ảnh hưởng khởi tạo model; split cố định) → mean ± std.
- **Kiểm định:** Wilcoxon signed-rank paired theo user trên NDCG@20/Recall@20 (full vs từng baseline/ablation), hiệu chỉnh Holm–Bonferroni; kèm bootstrap 95% CI (1000 lần lấy mẫu user). Báo cáo effect size (chênh lệch trung bình tương đối).
- Mapping kịch bản → giao thức:

| KB | Giao thức | Metric chính |
|---|---|---|
| KB1 | cold-user, n_obs ∈ {0,1,3,5} | Recall@20, NDCG@20 theo n_obs |
| KB2 | GTS-all | NDCG@20, Recall@20, Coverage, Head/Mid/Tail |
| KB3 | GTS-next + LOO-3 | NDCG@10, Recall@10 (HR@10), MRR@10 |
| KB4 | cold-item (only-cold & mixed) | Recall@20, NDCG@20 |
| Giải thích | test top-10 | validator pass rate, fallback rate, hallucination rate (kiểm tay 100 mẫu), Likert 1–5 (3 người chấm, 50 mẫu, Krippendorff α), latency |

### 4.3 Thiết kế ablation

Tất cả trên **GTS val** để chọn, báo cáo lại trên **test** cho cấu hình cuối.

| ID | Biến thể | Thành phần kiểm chứng | Kịch bản/metric quan sát |
|---|---|---|---|
| A0 | Full (LightGBM + 3 nhánh) | – | Tất cả |
| A1 | Nhánh 1 không content ($e^{ID}$ only) | Vai trò $t_i$ trong graph | KB2 tail, KB4 |
| A2 | Nhánh 1 không ID-dropout | Khả năng cold-item | KB4 |
| A3 | $w_{ui}$ uniform | Trọng số tin cậy | KB2 NDCG (graded) |
| A4 | Chỉ negative ngẫu nhiên | Hard negative r≤2 | KB2 |
| A5 | SASRec thường (bỏ CL) | CoSeRec | KB3 |
| A6 | CL chỉ Crop/Mask/Reorder | Augment Substitute/Insert theo tương quan | KB3, tail |
| A7 | Láng giềng chỉ cooc / chỉ content | Nguồn tương quan | KB3 |
| A8 | Bỏ gate $e_u$ (LSTUR) | Kết hợp dài–ngắn hạn | KB2, KB3 |
| A9 | Rating-3: drop khỏi chuỗi / coi là positive | Xử lý neutral | KB2, KB3 |
| A10 | Bỏ từng nhánh khỏi fusion (−N1, −N2, −N3) | Đóng góp mỗi nhánh | Tất cả |
| A11 | Fusion: RRF / Linear / Gated-Linear / LightGBM | Bộ hợp nhất | KB2, KB3 |
| A12 | LightGBM bỏ nhóm feature (user-item content, popularity, source flags) | Feature importance thực | KB2 |
| A13 | Encoder: TF-IDF / MiniLM / BGE-M3; trường text T+G vs full | Chất lượng $t_i$ | KB1, KB4 |
| A14 | Nhánh 3: bỏ Rocchio ($q=q_0$), bỏ pop-prior λ, bỏ nới lỏng | Thành phần cold-start | KB1 |
| A15 | Explanation: LLM tự do (không evidence, không validator) vs pipeline | Guardrail | hallucination rate |

---

## Phần 5: Phân công & quản lý rủi ro

### 5.1 Phân công module (TV1/TV2/TV3 – nhóm tự gán người)

| Thành viên | Vai trò | Module sở hữu (thư mục) | Hỗ trợ |
|---|---|---|---|
| **TV1 – Data & Evaluation lead** | Pipeline dữ liệu, split, evaluator, baseline đơn giản, fusion/reranker, thống kê | `src/data/`, `src/eval/`, `src/models/{pop,knn,ease}.py`, `src/fusion/`, `scripts/make_data.py`, `tests/test_data_*`, `tests/test_metrics.py` | Báo cáo chương Dữ liệu & Thực nghiệm |
| **TV2 – Graph & Content** | TMDB mapping/fetch, content embedding, Nhánh 1, Nhánh 3, protocol cold | `src/data/tmdb/`, `src/features/content.py`, `src/models/{bprmf,lightgcn,lightgcn_ca,content_rocchio}.py` | Review mapping tay (cùng TV1) |
| **TV3 – Sequential & Product** | Nhánh 2, GRU4Rec/SASRec baseline, LLM explanation, Streamlit app | `src/models/{gru4rec,sasrec,sasrec_cl}.py`, `src/augment/`, `src/explain/`, `app/` | Slide, video demo |

Tuần 1–3 cả nhóm hỗ trợ TV1/TV2 hoàn thành Phase 1 (TV3 viết data loader chuỗi + evaluator test cùng TV1).

### 5.2 Interface / contract giữa module

```python
# src/models/base.py  — mọi model (baseline & nhánh) kế thừa
class Recommender(ABC):
    name: str
    def fit(self, split_dir: Path, cfg: DictConfig) -> None: ...      # chỉ đọc fit.parquet + stats của stage
    def score(self, user_idx: np.ndarray, item_idx: np.ndarray) -> np.ndarray: ...   # điểm cặp (u,i) bất kỳ
    def score_all(self, user_idx: np.ndarray) -> np.ndarray: ...       # (B, N+1), cột 0 = -inf
    def save(self, out_dir: Path) -> None: ...
    @classmethod
    def load(cls, out_dir: Path) -> "Recommender": ...

# src/eval/export.py — viết artifacts/topk/{model}/{protocol}_{stage}.parquet (mask exclude, top-100)
def export_topk(model: Recommender, split_dir: Path, out: Path, k: int = 100) -> None: ...

# src/eval/evaluator.py — đầu vào duy nhất là file topk + target → metrics
def evaluate(topk_path: Path, split_dir: Path, ks=(10, 20), variant="all") -> tuple[dict, pd.DataFrame]: ...

# src/models/content_rocchio.py — cho app KB1
def recommend_cold(prefs: dict, filters: dict, history: list[tuple[int, int]], k: int = 20) -> list[dict]: ...

# src/explain/pipeline.py
def explain(user_idx: int, item_idx: int, history: pd.DataFrame, branch_scores: dict) -> dict: ...  # schema jsonl mục 2.3.5
```

Quy tắc làm việc: mỗi người chỉ sửa thư mục mình sở hữu; thay đổi schema/contract qua PR có review của TV1; config bằng Hydra/YAML (`configs/`), không hard-code đường dẫn; mọi thí nghiệm ghi `exp_id` + `config_hash` (W&B hoặc MLflow local, hoặc CSV log nếu muốn đơn giản).

### 5.3 Rủi ro & phương án dự phòng

| Rủi ro | Khả năng | Ảnh hưởng | Dấu hiệu sớm | Fallback |
|---|---|---|---|---|
| TMDB API bị chặn/giới hạn, key lỗi | Thấp | Cao | 401/429 liên tục | Cache chia sẻ chung; dùng bộ metadata TMDB công khai trên Kaggle (snapshot) map qua `tmdbId`; tệ nhất: text chỉ từ ML (title+genres) |
| GTS cho quá ít test user | Trung bình | Trung bình | `n_target_users(test) < 500` | Dời phân vị (60/75/87.5); dùng LOO-3 làm chính, GTS làm kiểm tra |
| CoSeRec không vượt SASRec | Trung bình | Thấp | Val không tăng sau tuning β | Giữ SASRec-content làm Nhánh 2, báo cáo ablation trung thực |
| LightGBM không vượt nhánh tốt nhất | Trung bình | Trung bình | Val NDCG thấp hơn | Kiểm tra rò rỉ/feature drift giữa meta và test; dùng Gated-Linear (tune trên meta) |
| Refit 3 stage tốn thời gian | Trung bình | Trung bình | Một lần train > 1h | Phương án group-K-fold (mục 2.2.5); giảm `max_len` 100; ML-1M LightGCN dùng sparse matmul GPU (Colab/Kaggle) |
| Rò rỉ dữ liệu không phát hiện | Trung bình | Rất cao | Kết quả "quá tốt" (ví dụ Recall@20 tăng vọt khi thêm 1 feature) | Data gates G4–G7; test "shuffle-label" (reranker với nhãn xáo trộn phải ≈ ngẫu nhiên); audit danh sách feature cấm |
| LLM chậm / bịa / tiếng Việt kém | Trung bình | Thấp | Pass rate < 80% | Precompute offline; chuyển Qwen 3B; tăng ràng buộc grammar; template fallback luôn sẵn |
| Xung đột phiên bản thư viện (torch, numpy 2, RecBole) | Trung bình | Trung bình | Lỗi import | Lock môi trường; RecBole chỉ là tùy chọn |
| Lệch tiến độ một thành viên | Trung bình | Cao | Trễ gate tuần 3/8 | Contract cho phép ghép module độc lập; baseline đã đủ để có kết quả; cắt optional (BERT4Rec, LSTUR, cold×cold) |

---

## Phần 6: Cấu trúc repository

```
movie-recsys-it4613/
├── README.md                     # cách cài, tải dữ liệu, tái lập kết quả
├── pyproject.toml / uv.lock      # khóa phiên bản
├── Makefile                      # setup | data | baselines | train | rerank | explain | results | app | test
├── .env.example                  # TMDB_API_KEY=...  (KHÔNG commit .env)
├── .gitignore                    # data/raw, data/interim, data/processed, artifacts/models
├── configs/
│   ├── data/{ml-1m,ml-100k}.yaml          # đường dẫn, weights, max_len, min_pos
│   ├── split/{gts,loo,cold}.yaml          # quantiles, tỷ lệ cold, seed
│   ├── model/{mostpop,itemknn,ease,bprmf,lightgcn,lightgcn_ca,gru4rec,sasrec,sasrec_cl,content_rocchio}.yaml
│   ├── fusion/{lgbm,linear,gated_linear,rrf}.yaml
│   ├── explain/qwen.yaml
│   └── experiment/{main,ablation_*}.yaml
├── data/                          # xem mục 2.3.1 (chỉ commit README + mapping_review.csv)
├── src/recsys/
│   ├── data/
│   │   ├── parse_movielens.py
│   │   ├── tmdb/{client.py,mapping.py,flatten.py}
│   │   ├── build_core.py          # items, users, interactions, labels/weights
│   │   ├── split.py               # gts, loo, cold → fit/target/exclude
│   │   ├── stats.py               # item/user stats, pop groups, cooc, neighbors (theo stage)
│   │   ├── sequences.py           # seq_train / seq_eval
│   │   └── loaders.py             # torch Dataset/DataLoader dùng chung
│   ├── features/
│   │   ├── text.py                # template item text
│   │   ├── content.py             # BGE-M3 encode, entity centroids
│   │   └── rerank_features.py
│   ├── models/
│   │   ├── base.py
│   │   ├── pop.py  knn.py  ease.py  bprmf.py  lightgcn.py  lightgcn_ca.py
│   │   ├── gru4rec.py  sasrec.py  sasrec_cl.py
│   │   └── content_rocchio.py
│   ├── augment/coserec.py         # crop, mask, reorder, substitute, insert
│   ├── fusion/{candidates.py,lgbm_ranker.py,linear.py,rrf.py,router.py}
│   ├── explain/{evidence.py,prompt.py,llm_backend.py,validator.py,templates.py,pipeline.py}
│   ├── eval/{metrics.py,evaluator.py,export.py,significance.py,longtail.py}
│   └── utils/{seed.py,io.py,logging.py,manifest.py}
├── scripts/
│   ├── download_data.sh
│   ├── make_data.py               # chạy toàn bộ Phần 2 cho 1 dataset
│   ├── train.py                   # python scripts/train.py model=sasrec_cl split=gts stage=meta
│   ├── run_stage.py               # fit + export topk cho 1 model × protocol × stage
│   ├── build_rerank.py
│   ├── generate_explanations.py
│   └── make_tables.py             # tổng hợp results/*.csv + kiểm định
├── notebooks/
│   ├── 00_eda.ipynb  01_mapping_qc.ipynb  02_embedding_qc.ipynb (t-SNE theo genre)
│   └── 10_results_analysis.ipynb
├── artifacts/                     # xem mục 2.3.1 (không commit model nặng)
├── app/
│   ├── streamlit_app.py           # 4 tab: KB1 Onboarding | KB2 Trang chủ | KB3 Xem tiếp | KB4 Phim mới
│   ├── services.py                # load artifact, gọi recommend_cold / topk / explain cache
│   └── assets/{placeholder.png,tmdb_logo.svg}
├── tests/
│   ├── test_data_gates.py         # G1–G10
│   ├── test_split_leakage.py
│   ├── test_metrics.py            # ví dụ tính tay
│   ├── test_models_smoke.py       # mỗi model fit/score trên ml-100k mini trong < 60s
│   └── test_explain_validator.py
├── reports/{eda_ml1m.md, figures/, final_report/}
└── .github/workflows/ci.yml       # ruff + pytest (ml-100k subset)
```

---

### Phụ lục A – Hyper-parameter khởi điểm (ML-1M)

| Model | Tham số |
|---|---|
| CA-LightGCN | d=64, layers=3, lr=1e-3, batch=4096, τ=0.15, N_neg=64, p_hard=0.25, ID-dropout=0.2, wd=1e-4, epochs ≤ 200 (early stop patience 10 theo NDCG@20 meta) |
| SASRec-CL | d=64, blocks=2, heads=2, max_len=200, dropout=0.2, lr=1e-3, batch=256, β (CL)=0.1, τ_cl=1.0, augment: crop η=0.6, mask γ=0.3, reorder β=0.2, substitute/insert ratio 0.3; chuỗi < 10 → không dùng Crop |
| Rocchio | α=1.0, β=0.75, γ=0.15, λ_pop=0.05 (tune trên meta); thứ tự nới lỏng: country → year (±5, ±10, bỏ) → genre AND → genre OR → bỏ director/actor |
| LightGBM | objective=lambdarank, metric=ndcg@10,20, lambdarank_truncation_level=20, num_leaves=63, lr=0.05, min_data_in_leaf=50, feature_fraction=0.8, bagging_fraction=0.8, early_stopping=100, M (top/nhánh)=100 |
| LLM | Qwen2.5-1.5B-Instruct (GGUF Q4_K_M qua llama.cpp, grammar JSON) hoặc vLLM guided JSON; temperature=0.2, max_tokens=120 |

### Phụ lục B – Validator giải thích (quy tắc)
1. Parse JSON đúng schema (`reason_type` thuộc enum, `anchor_item_ids` ⊂ evidence.anchor_items).
2. Mọi tiêu đề phim/tên người xuất hiện trong `text` phải thuộc evidence (so khớp với từ điển tên phim & người của catalog; tên thuộc catalog nhưng ngoài evidence → lỗi).
3. Không chứa số liệu (điểm, năm, rating) khác với evidence.
4. Độ dài 10–45 từ, một câu, tiếng Việt.
5. Vi phạm bất kỳ → `source="template"`, ví dụ template: *"Gợi ý vì bạn đã thích {anchor_title} – cùng thể loại {genre_1}, {genre_2}."*
