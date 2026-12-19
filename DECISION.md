# DECISION LOG

Trạng thái: **Accepted** | **Pending** | **Superseded**. Thêm quyết định mới ở cuối, không sửa lịch sử (đổi ý thì thêm mục mới và đánh dấu mục cũ Superseded).

| ID | Ngày | Quyết định | Lý do | Trạng thái |
|---|---|---|---|---|
| D-001 | 2026-12-17 | Rating 3 = neutral: giữ trong chuỗi đầu vào và mask đánh giá; không là cạnh đồ thị/target/negative | Giữ tín hiệu "đã xem", tránh nhiễu nhãn (plan 2.1.5) | Accepted |
| D-002 | 2026-12-17 | Trọng số w: rating 5 = 1.0, 4 = 0.6; hard negative = rating ≤2 | Độ tin cậy tăng theo rating; có ablation A3/A4 | Accepted |
| D-003 | 2026-12-17 | Chia 3 stage `meta→val→test`, refit base model mỗi stage, LightGBM chỉ train ở meta | Tránh điểm in-sample làm rò rỉ vào reranker (plan 2.2.5) | Accepted |
| D-004 | 2026-12-17 | GTS là giao thức chính; LOO-3 để so với văn liệu; cold-start tách protocol riêng | LOO có rò rỉ thời gian toàn cục | Accepted (xem D-006) |
| D-005 | 2026-12-17 | Cấm TMDB `vote_*`/`popularity` trong model; bỏ online-update CoSeRec; LSTUR gate là tùy chọn; thêm ID-dropout, EASE, RecentPop; bỏ UserKNN | Rò rỉ thời gian / giảm độ phức tạp (plan Phần 1) | Accepted |
| D-006 | 2026-12-18 | **Giữ GTS 70/80/90.** Reranker GTS train trên meta (378 user warm, ~13.8k positive) + augmentation cắt lịch sử (plan 2.2.5) + group K-fold theo user để chọn cấu hình. LOO-3 là protocol song song (6,034 user/stage). User mới hoàn toàn của GTS (natural_cold 529/613/27) dùng đánh giá KB1/Nhánh 3 | Đo thực tế: dời mốc 60/75/87.5 → warm meta/val/test = 159/474/1,153; 50/70/85 → 177/469/1,154 (tệ hơn). Nguyên nhân cấu trúc: 62.9% user chấm xong trong <1 ngày nên rất ít user có nhiều phiên | Accepted – rủi ro: meta/val < ngưỡng 500 → kết luận trên GTS cần CI/bootstrap rộng, báo trong báo cáo |
| D-007 | 2026-12-18 | Mapping TMDB dùng `links.csv` của ml-32m làm tầng T1; 51 phim còn lại qua T2–T4 | links phủ 98.7% | Accepted |
| D-008 | 2026-12-18 | Cấu trúc repo gốc là `movie-recommender/`; dữ liệu raw giải nén tay (server GroupLens lỗi chuỗi chứng chỉ trên máy này) | Không thêm root CA vào hệ thống | Accepted |
| D-009 | 2026-12-18 | `target.parquet` có thêm giá trị `user_type = sparse` (1–4 sự kiện trong fit); natural_cold nằm **chung** file target (không tách `target_natural_cold.parquet`) | Đơn giản; metric chính lọc `user_type == warm` | Accepted (lệch plan 2.2.2) |
| D-010 | 2026-12-18 | Head/Mid/Tail: Head = prefix nhỏ nhất đạt ≥20% tương tác, Tail = suffix nhỏ nhất đạt ≥20% (chỉ pop>0), pop=0 → `cold`; tính trên fit mỗi stage (có test tính lại độc lập) | Cụ thể hoá plan 2.1.7. ML-1M: Head ≈113 phim, Tail ≈ 2.5k phim | Accepted |
| D-011 | 2026-12-18 | `exclude.parquet` chỉ có user có target; cold dùng thêm `exclude_cold_item` (qua `exclude_extra`: item cold user đã chấm <4) và `exclude_cold_user.parquet` (mọi item đến hết onboarding). Protocol cold chỉ có stage `test` + `val_warm_target.parquet` để early-stop | Tránh gợi ý lại phim đã xem; khớp plan 2.2.4 | Accepted |
| D-012 | 2026-12-18 | Chọn mapping: tmdb_id chỉ nhận khi `map_confidence ≥ 0.85`; match bằng search với conf <0.95 bị gắn `needs_review`; hai movie_id trùng tmdb_id (ví dụ 811/860, 1741/1795, 1758/2563) **giữ nguyên là 2 item** (bản trùng của MovieLens) và gắn review | Không tự gộp item để không đổi item_idx/catalog; kéo theo vài item cùng metadata | Accepted |
| D-013 | 2026-12-18 | Embedding encode ở fp16 rồi chuẩn L2 lại bằng float32; encoder đóng băng, template v1, không dùng overview_vi | Nhanh; GPU chung với tiến trình khác (~9 GB trống) | Accepted |

## D-014 – Tie-break trong cùng giây: hash tất định thay vì `movie_id` (Phase 2, 2026-12-18)
- **Phát hiện:** khi chạy GRU4Rec trên ML-1M/LOO (meta) NDCG@20 = 0,174, gấp đôi EASE (0,088). Kiểm tra: 44,8% target LOO cùng giây với sự kiện cuối trong `fit`, và 100% số đó có `item_idx` lớn hơn. Nguyên nhân: Phase 1 sắp xếp `(user, ts, movie_id)`, nên thứ tự trong cùng giây là *id tăng dần* (nhân tạo, 77% rating trùng giây). Mô hình tuần tự học được "id kế tiếp lớn hơn", và mục tiêu LOO bị lệch về phim có id cao.
- **Quyết định:** thứ tự trong cùng `(user, ts)` dùng hash tất định của `(seed, user_id, movie_id)` (`pd.util.hash_array`). Vẫn tất định, không phụ thuộc id. Thêm test `test_same_second_order_is_not_item_id_order`. Dữ liệu `ml-1m`, `ml-100k` đã build lại; schema không đổi, chỉ đổi `seq_pos` và các target LOO. Số liệu GTS (cửa sổ theo `ts`) gần như không đổi.
- **Hệ quả:** mọi kết quả sequential tạo trước D-014 là vô hiệu. Thứ tự thật trong cùng giây vẫn không biết, nên kết luận về mô hình tuần tự cần ghi chú giới hạn này trong báo cáo.

## D-015 – Quy ước cài đặt baseline (Phase 2)
- `cfg` là `dict` thuần (PyYAML), không dùng Hydra/OmegaConf; mỗi model có `DEFAULTS`. Lưới siêu tham số nằm trong `recsys/eval/runner.py`.
- GRU4Rec/SASRec dùng cross-entropy full-softmax trên toàn catalog (không BCE + 1 negative như SASRec gốc); loss chỉ tính tại vị trí mà item kế tiếp là positive (`loss_mask`). Đầu vào chuỗi gồm cả rating 3 và âm.
- Early stopping của model torch chỉ dùng target của stage `meta`; stage `val`/`test` dùng lại số epoch tốt nhất ở meta (không nhìn target của chính stage).
- User không có lịch sử trong `fit` (natural_cold) được chấm bằng MostPop (fallback ở `Recommender.score_all`).
- Test chỉ chạy qua `--final-test --i-know-test-runs-once` (5 seed), chưa chạy.

## D-016 – Sửa lỗi runner Phase 2: file `topk` của stage meta (2026-12-18)
- **Lỗi:** `run_protocol` ghi `artifacts/topk/{model}/{protocol}_meta.parquet` cho *mỗi* cấu hình trong lưới nên file cuối cùng thuộc cấu hình cuối lưới, không phải cấu hình tốt nhất. Hậu quả: các dòng `stage=meta` trong `results/baselines_*.csv` (itemknn, ease, lightgcn, gru4rec, sasrec…) báo số của cấu hình cuối, và file contract dùng cho reranker (meta) sai cấu hình.
- **Không bị ảnh hưởng:** việc chọn cấu hình (dùng `NDCG@20` tính ngay trong vòng lặp), bảng `tuning_*.csv`, mọi dòng `stage=val` (refit cấu hình tốt nhất) và `summary` val.
- **Sửa:** ghi ra file tạm, chỉ cấu hình tốt nhất được đổi tên thành file contract; thêm `refresh_meta` (`run_baselines.py --refresh-meta`) để dựng lại dòng meta + file topk meta của cấu hình đã chọn (epoch cố định, không đụng val/test). Đã chạy lại cho mọi model.

## D-017 – Quyết định/lệch plan trong Phase 3 (2026-12-18)
**Nhánh 1 – CA-LightGCN (`models/lightgcn_ca.py`)**
- Điểm = cosine (user, item) chia τ=0,15; loss softmax lấy mẫu (64 negative, 25% hard negative = rating ≤2 của chính user nếu có), trọng số `w_ui`. Item không có cạnh nào trong fit (cold) dùng *chỉ* e⁰ (không có tín hiệu lan truyền) và e^ID bị buộc = 0.
- **ID-dropout phải mô phỏng đúng trạng thái cold (`cold_sim`).** Bản đúng-plan (v1: chỉ zero e^ID của item bị drop, item vẫn nhận lan truyền) cho Recall@20 cold-item = 0,068 ≈ ngẫu nhiên (0,062): lúc train item bị drop vẫn có láng giềng, lúc chấm cold thì không. v2: item bị drop cũng bị cắt khỏi lan truyền (final = e⁰), đúng như khi chấm → 0,287. **Công khai:** v2 được thiết kế *sau khi* đã thấy số cold của v1 (đích cold mang tính test, protocol cold train một lần). Lý do sửa là cơ chế, không phải dò siêu tham số trên đích; p=0,2 giữ nguyên, các biến thể A1/A2 chỉ báo cáo. Số v1 lưu ở `results/cold_item_ml-1m_v1_as_planned.csv`. Chưa có tập dev cold độc lập (GTS meta chỉ có 3 user có target phim mới) → cần tạo cold-dev từ stage meta nếu muốn tune thêm.
- Lưới tuning thu gọn: lr=5e-3, layers∈{2,3} (v1 cho thấy lr/layers phẳng: NDCG@20 meta 0,0737–0,0743).

**Nhánh 2 – SASRec-CL (`models/sasrec_cl.py`, `augment/coserec.py`)**
- Item = `e_ID·m_i + W t_i`; rating embedding cộng vào đầu vào; token Mask = item 0/rating 0 (encoder coi như padding, giữ vị trí); item chèn vào (Insert) kế thừa rating của item đứng trước. Gate `e_u` (LSTUR) **chưa làm** (tùy chọn theo D-005); A9 (xử lý rating 3) để Phase 6.
- Loss đối nghịch β=0,1 theo plan làm *giảm* NDCG@20 meta LOO từ 0,2075 → 0,1732; quét β∈{0,01; 0,03; 0,1} và chọn trên meta → β=0,01. Biến thể không CL (`sasrec_cl_b0`) giữ làm ablation A5.

**Nhánh 3 – Rocchio (`models/content_rocchio.py`, `eval/cold.py`)**
- `λ_pop`, `γ` tuning trên **meta của user warm** (không dùng đích cold): tối ưu λ=0,8, γ=0,15 (λ=0,05 mặc định của plan quá nhỏ, cho 0,023 vs 0,042). Báo cả `plan_default` lẫn `meta_tuned` trong `results/cold_user_*.csv`. Thử chuẩn hoá z-score hai thành phần: không hơn (0,0417 vs 0,0420) nên bỏ.
- Bộ lọc ràng buộc + nới lỏng xếp hạng theo *mức nới đầu tiên mà item thỏa* rồi theo điểm → luôn đủ K và khớp chặt luôn đứng trước (có test).
- **Tiêu chí 3.5 "vượt Genre-Pop ở n_obs=0" KHÔNG đạt** (Rocchio 0,124 vs Genre-Pop 0,155 NDCG@20): trên ML-1M popularity chi phối, nội dung gần như không thêm thông tin ngoài "phổ biến trong thể loại". Genre-Pop định nghĩa lại là "phim phổ biến nhất có ≥1 thể loại khai báo" (bản đếm số thể loại khớp trước cho 0,073, quá yếu để làm baseline). Nội dung vẫn có giá trị cho cold-item (KB4) và làm feature cho fusion (Phase 4).
- Cold-user: 5 positive onboarding bị loại khỏi target; `exclude_cold_user` mask mọi item đã chấm.

**Xuất nhánh (3.7):** chỉ xuất `topk` top-100 (contract); file `artifacts/scores/*_cand.parquet` phụ thuộc tập union candidate nên làm ở 4.1 qua `Recommender.score`. Stage `test` được refit + xuất topk bằng cấu hình đã chọn ở val, **không tính metric nào với target test**.

## D-018 – Protocol `cold_dev` và kết luận cho 3.5 (2026-12-18)
- **`splits/cold_dev` (mới, `make data`/`recsys.data.split --protocols cold_dev`):** bản sinh đôi của protocol cold để tune thành phần cold-start mà không chạm đích cold. Vũ trụ = sự kiện có `ts` < mốc T1 của GTS meta, bỏ mọi thực thể của split cold thật (cold item/user thật không xuất hiện), giữ user có ≥10 positive; vẽ lại 325 cold item / 416 cold user (seed+1), `pos_rank_from_end` tính lại trong vũ trụ này. Dựng lại split cold thật: **file giống hệt trước đó** (so sánh từng parquet). Có test (`tests/test_cold_dev.py`): rời nhau, không có gì sau cắt meta.
- **Xác nhận độc lập cho CA-LightGCN (D-017):** trên cold-dev, v1 (không `cold_sim`) Recall@20 = 0,067 ≈ ngẫu nhiên (0,067); v2 = 0,277 (BGE-KNN 0,193); p=0,5 cho 0,281 (không khác p=0,2 đáng kể → giữ 0,2); A2 (không ID-dropout) 0,232; A1 (không content) = MostPop 0,039. Tức lỗi v1 và bản sửa tái lập trên dữ liệu mà tôi chưa từng nhìn khi thiết kế.
- **Nhánh 3 trên cold-dev (NDCG@20, n_obs 0/1/3/5):** MostPop 0,151, Genre-Pop 0,149, Rocchio(λ=0,8) 0,134–0,139. Thử thêm bộ chấm `pop + w·z(cos)` (có/không cộng thưởng thể loại khai báo, có/không q0, γ∈{0;0,15}, w∈{0…0,8}): không biến thể nào vượt MostPop/Genre-Pop; w>0 chỉ đổi độ chính xác lấy đa dạng (n_obs=5: w=0 → NDCG 0,147, Coverage@10 0,004; w=0,8 → NDCG 0,041, Coverage 0,093, tail 10%). Cùng chiều với đích cold thật (Genre-Pop 0,155 > Rocchio 0,124).
- **Kết luận 3.5:** tiêu chí "vượt Genre-Pop ở n_obs=0" không đạt được bằng cách chỉnh nhánh nội dung; trên ML-1M user mới chủ yếu xem phim phổ biến nên popularity gần tối ưu theo NDCG. Đề xuất sửa tiêu chí thành: (i) luôn trả đủ K, (ii) NDCG không kém Genre-Pop quá một ngưỡng cho trước khi bật chế độ đa dạng (w nhỏ), (iii) nhánh đóng góp ở fusion (Phase 4/A10). **Trạng thái: Accepted (2026-12-19, nhóm đồng ý).**
- **Tiêu chí 3.5 đã chốt:** (i) luôn trả đủ K — đạt (test). (ii) ở chế độ w≈0 NDCG@20 ≥ 95% Genre-Pop — đạt trên cold-dev (w=0,02: 0,148 vs 0,149, ≈99%); đường cong NDCG–Coverage theo w (`results/cold_dev_user_ml-1m.csv`) được báo cáo thay vì đặt ngưỡng cứng, vì không cấu hình nào vừa giữ NDCG vừa tăng Coverage đáng kể (w≥0,4: Coverage@10 ≈ 0,2 nhưng NDCG ≈ 0,07). (iii) đóng góp của nhánh ở fusion kiểm bằng ablation A10/A14 ở Phase 4; **nếu không có đóng góp thì ghi trung thực**, không quay lại chỉnh 3.5. Khi n_u=0 trong demo dùng Genre-Pop hoặc gated w nhỏ thay vì Rocchio thuần (lệch routing plan 1.3). Báo cáo ghi đây là kết quả âm, số cold-user lạc quan vì khai báo suy từ hành vi thật.

## D-019 – Độ bền theo seed trên val (2026-12-18)
Chạy lại 5 seed (2026–2030) các cấu hình đã chọn ở meta/val (epoch cố định), chỉ trên **val**; so sánh có ghép cặp theo user (bootstrap 2000 lần, khoảng 95%). Script `scripts/run_seeds.py`, kết quả `results/seeds_ml-1m_{gts,loo}[_summary].csv`.
- **LOO, NDCG@20 (mean ± std):** LightGCN 0,0705 ± 0,0004; CA-LightGCN 0,0717 ± 0,0011; SASRec 0,1935 ± 0,0199; SASRec-CL 0,2043 ± 0,0027; SASRec-CL-b0 0,2041 ± 0,0013.
  - SASRec-CL − SASRec = +0,0108 [+0,0081; +0,0135] (có ý nghĩa; phần lớn nhờ std giảm 0,0199 → 0,0027). Recall@20 tail 0,17 → 0,21, Coverage@10 0,60 → 0,67.
  - SASRec-CL − SASRec-CL-b0 = +0,0002 [−0,0016; +0,0018] (không khác biệt). CA-LightGCN − LightGCN = +0,0012 [−0,0018; +0,0042] (không khác biệt).
- **GTS, NDCG@20:** LightGCN 0,1472 ± 0,0011; CA-LightGCN 0,1357 ± 0,0020; SASRec 0,1215 ± 0,0050; SASRec-CL 0,1105 ± 0,0085; SASRec-CL-b0 0,1160 ± 0,0110.
  - CA-LightGCN − LightGCN = −0,0115 [−0,0254; +0,0012]; SASRec-CL − SASRec = −0,0110 [−0,0262; +0,0036]; SASRec-CL − b0 = −0,0055 [−0,0176; +0,0065]: đều không có ý nghĩa.
  - Đổi lại, Coverage@10 tăng mạnh (LightGCN 0,066 → CA 0,220; SASRec 0,040 → CL 0,203) và Recall@20 tail từ ≈0 lên 0,009 (CA) / 0,016 (CL).
- **Kết luận:** nhánh content/CL không thắng rõ về NDCG; giá trị nằm ở độ ổn định (LOO) và độ phủ/đuôi (GTS). Phương sai seed ở GTS lớn (std SASRec 0,005–0,011) nên không diễn giải chênh lệch nhỏ giữa các SASRec. Chỉ số trên val, chưa chạm test. **Trạng thái: Accepted (2026-12-19, nhóm đồng ý).**
- **Hệ quả đã chốt:** giữ cả ba nhánh cho Phase 4 (là feature cho fusion; CA-LightGCN là nhánh duy nhất cho cold-item). SASRec-CL − b0 ≈ 0 cho thấy lợi thế so với SASRec nhiều khả năng đến từ content/rating embedding chứ không phải loss đối nghịch (phân biệt bằng A5/A6): báo cáo không khẳng định CoSeRec có lợi, không đầu tư thêm vào CL. Không diễn giải chênh lệch nhỏ giữa các SASRec trên GTS (std seed 0,005–0,011).

## D-020 – Mặc định `recommend_cold`: `lam_pop` = 0,8 thay vì 0,05 của plan (2026-12-19)
- **Vấn đề:** plan Phụ lục A đặt λ_pop = 0,05. Trên cold-user (`results/cold_user_ml-1m.csv`, `plan_default`) Rocchio với λ=0,05 chỉ đạt NDCG@20 ≈ 0,03–0,04 (gần ngẫu nhiên), trong khi MostPop 0,149 và Rocchio λ=0,8 0,124–0,128. API sản phẩm của KB1 mà để mặc định 0,05 thì app trả danh sách kém.
- **Quyết định:** `recommend_cold(..., lam_pop=PRODUCT_LAM_POP)` với `PRODUCT_LAM_POP = 0.8` ([content_rocchio.py](src/recsys/models/content_rocchio.py)). Giá trị 0,8 đã chọn trên meta của user warm (D-017), không chọn trên đích cold nên không làm bẩn đánh giá. Tham số vẫn ghi đè được. `ContentIndex.score` và cấu hình thí nghiệm không đổi (`plan_default` vẫn được báo cáo để so sánh). Test `test_recommend_cold_default_is_popularity_aware`.
- **Giới hạn:** λ=0,8 làm danh sách nghiêng về phim phổ biến (Coverage@10 ≈ 0,008–0,014 trên cold-dev). Nếu cần đa dạng hơn thì hạ λ hoặc dùng chế độ đa dạng (D-018); tiêu chí liên quan đã chốt ở D-018. **Trạng thái: Accepted (2026-12-19, nhóm đồng ý).** Tab KB1 nên có thanh trượt đa dạng (hạ λ/tăng w) để người dùng tự đổi, không tinh chỉnh số mặc định thêm.

## D-021 – Schema freeze (1.10) và feature freeze các nhánh (3.8) (2026-12-19)
- **Quyết định (nhóm đồng ý):** chốt cả hai, trạng thái **Accepted**. Mốc code: commit `fe81e81` (122 test pass, ruff sạch).
- **Schema freeze (1.10):** schema `data/processed/{ds}/…` gồm D-009..D-014 và `splits/cold_dev` (D-018) là bản chốt. Từ đây chỉ được **thêm cột/file**, không đổi tên hay đổi ý nghĩa (CLAUDE.md quy tắc 7); thay đổi cần mục D mới. `pytest` (G1–G10) phải xanh sau mọi thay đổi pipeline dữ liệu.
- **Feature freeze (3.8):** ba nhánh `lightgcn_ca`, `sasrec_cl`, `content_rocchio` với cấu hình đã chọn ở meta/val (`artifacts/topk/{branch}/{gts,loo}_config.json`) là đầu vào của Phase 4. Không đổi kiến trúc/siêu tham số nhánh để "cứu" fusion; sửa lỗi thật thì ghi mục D mới và xuất lại topk cho cả ba stage.
  - Dấu vết (sha256 rút gọn của 6 file topk meta/val/test × {gts,loo} + 2 config, mỗi nhánh): `lightgcn_ca` 8545f8a4f6e82ead · `sasrec_cl` 9cce4b1953771223 · `content_rocchio` a764bdb25a87031b. Artifact không commit, dùng để phát hiện bị xuất lại ngoài ý muốn.
  - **Không làm gate `e_u` (LSTUR)** (tùy chọn theo D-005): ablation A8 ghi N/A trong báo cáo; kết hợp dài–ngắn hạn chỉ qua fusion (điểm/rank hai nhánh làm feature). Báo cáo không khẳng định mô hình hóa tường minh sở thích dài + ngắn hạn trong cùng một mô hình.
  - Đã biết, giữ nguyên: Rocchio GTS λ=3,2 (biên lưới, ≈ MostPop); tiêu chí 3.5(iii) kiểm ở Phase 4.

## D-022 – Candidate union (Phase 4.1) (2026-12-19)
- **Cách dựng:** mỗi (protocol, stage) refit 3 nhánh trên `fit` của stage với cấu hình đóng băng (D-021, `artifacts/topk/{model}/{protocol}_config.json`); ứng viên = hợp top-100 của 3 nhánh sau khi mask phim ngoài catalog và `exclude`. Mỗi ứng viên giữ điểm thô và hạng full-ranking của *cả ba* nhánh (kể cả nhánh không chọn nó) → K_cand nhỏ hơn chỉ là lọc `rank_full ≤ K`, không cần dựng lại. Code `src/recsys/fusion/candidates.py`, `scripts/build_candidates.py`.
- **Artifact:** `artifacts/scores/{model}/{protocol}_{stage}_cand.parquet` (đúng contract plan 2.3.5) và **thêm** `artifacts/reranker/{protocol}/candidates_{stage}.parquet` (user_idx, item_idx, `src_{lgcn,seq,cont}`, `n_src`) vì plan chưa có file ứng viên riêng. `artifacts/reranker/` thêm vào `.gitignore` như `scores/`, `topk/`. Chỉ ghi thêm, không đổi `artifacts/topk`.
- **Chống rò rỉ:** dựng chỉ đọc `exclude.parquet` của stage; `candidate_recall` từ chối `stage == "test"` (có test) và script không tính recall ở test. Stage test được dựng để dùng khi chạy cuối, không đo gì với target test.
- **Tính tái lập:** refit khớp file topk đóng băng 100% user cho GTS; ở LOO lệch 0,03–0,1% số user (1 item sát hạng 100, do GPU không bit-exact): `sasrec_cl` meta 99,90%, `lightgcn_ca` val 99,92%, `sasrec_cl` test 99,97%. File topk đóng băng vẫn là contract; điểm ở `_cand` lấy từ lần refit này.
- **Định nghĩa candidate recall:** trung bình theo user warm có target của |T∩C|/|T|, kèm hit-rate, `oracle_Recall@20` (trần của mọi reranker = min(|T∩C|,20)/min(20,|T|)) và recall theo head/mid/tail; báo cho union và từng nhánh, M ∈ {20,30,50,100}.
- **K_cand:** chưa chốt. Chọn ở 4.3 trên val theo NDCG của pipeline (đánh đổi kích thước ứng viên và trần recall); hiện giữ M=100 mỗi nhánh. Giá trị M=100 cho ~223 ứng viên/user ở LOO nhưng ~344 ở GTS warm (plan ước 200–250).
