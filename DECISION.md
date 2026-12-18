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
