# Danh sách đầu việc theo thứ tự thực hiện (từ IMPLEMENTATION_PLAN.md)

Ký hiệu: **TV1** = Data & Eval · **TV2** = Graph & Content · **TV3** = Sequential & Product · `[ALL]` = cả nhóm.
`→` = phụ thuộc vào việc trước. Mỗi việc có "Xong khi" để tự kiểm.

## Phase 0 – Setup & EDA (tuần 1)
| # | Việc | Người | Xong khi |
|---|---|---|---|
| ✅ 0.1 | Tải dữ liệu thô (ml-1m, ml-100k, ml-32m → chỉ lấy `links.csv`, `movies.csv`), kiểm md5 | TV1 | `data/raw/*` đủ file; md5 khớp trang GroupLens |
| ✅ 0.2 | Đăng ký TMDB API key, tạo `.env` | TV2 | `curl /movie/603` trả JSON |
| ✅ 0.3 | Tạo repo theo Phần 6, `pyproject`/lock, Makefile, ruff, pytest CI (đã thêm `.github/workflows/ci.yml`, `uv.lock`) | TV1 | 3 người chạy `make setup && make test` được |
| ✅ 0.4 | EDA ML-1M: phân bố rating, n_u, popularity (long-tail), rating theo tháng, tỷ lệ cùng giây, độ thưa | TV3 | `reports/eda_ml1m.md`; xác nhận gate G1 (1,000,209 dòng) |
| ✅ 0.5 | Chốt config chung (seed=2026, weights, max_len, min_pos=5) | [ALL] | `configs/data/*.yaml` đã merge |

## Phase 1 – Data pipeline (tuần 2–3) → Phase 0
| # | Việc | Người | Xong khi |
|---|---|---|---|
| ✅ 1.1 | Parse MovieLens (`parse_movielens.py`): title_clean/alt, year, genres | TV1 | `interim/{ds}/movies_ml, users_ml, ratings_clean.parquet` |
| ✅ 1.2 | Mapping TMDB tầng T1–T5 (`links.csv` → imdb find → search → review) | TV2 | `tmdb_mapping.parquet`; ≥98% conf ≥0.85 |
| ✅ 1.3 | Fetch TMDB có cache + retry, flatten | TV2 → 1.2 | `tmdb_flat.parquet`; đưa lên Drive để cả nhóm dùng chung |
| ✅ 1.4 | Review tay các phim map mơ hồ | TV1+TV2 → 1.2 | `mapping_review.csv` commit (`ml-1m` xong 99.79%; `ml-100k` optional) |
| ✅ 1.5 | Build `items/users/interactions.parquet` (nhãn, w, gain, seq_pos, lọc ≥5 positive) | TV1 → 1.1 | G2, G3 pass |
| ✅ 1.6 | Item text template + encode BGE-M3 + entity centroids | TV2 → 1.3 | `item_content_bge-m3.npy` (N+1,1024); G9 pass |
| ✅ 1.7 | Split GTS, LOO-3, cold (meta/val/test) | TV1 → 1.5 | fit/target/exclude mỗi stage; G4–G6, G10 pass |
| ✅ 1.8 | Thống kê theo stage: item/user stats, Head/Mid/Tail, graph_edges, cooc, neighbors | TV1 → 1.7 | G7 pass |
| ✅ 1.9 | `seq_train` / `seq_eval` + DataLoader chung | TV3 → 1.7 | smoke test batch trên ml-100k |
| ✅ 1.10 | Test chống rò rỉ + chốt schema (**freeze cuối tuần 3**) | TV1 | `make data DS=ml-1m` chạy end-to-end; G1–G10 xanh |

## Phase 2 – Evaluator & baselines (tuần 3–5) → 1.7
| # | Việc | Người | Xong khi |
|---|---|---|---|
| ✅ 2.1 | `Recommender` base + `export_topk` + evaluator full-ranking + metrics (+ longtail, coverage) | TV1 | unit test metric khớp ví dụ tính tay |
| ✅ 2.2 | MostPop, RecentPop, ItemKNN, EASE | TV1 → 2.1 | topk + metric trên meta/val |
| ✅ 2.3 | BPR-MF, LightGCN (ID) | TV2 → 2.1 | như trên |
| ✅ 2.4 | GRU4Rec, SASRec | TV3 → 2.1, 1.9 | đối chiếu độ lớn với văn liệu (LOO) — ◐ chưa đối chiếu RecBole; xem STATUS |
| ✅ 2.5 | TF-IDF-KNN, BGE-KNN | TV2 → 1.6 | |
| ✅ 2.6 | Bảng baseline `results/baselines_{gts,loo}.csv` | TV1 | tune trên meta, chọn trên val |

## Phase 3 – Ba nhánh (tuần 5–8) → Phase 2
| # | Việc | Người | Xong khi |
|---|---|---|---|
| ✅ 3.1 | CA-LightGCN: `e_ID + f(t)`, ID-dropout, loss có `w_ui` + hard negative | TV2 | ≥ LightGCN(ID) trên val, hoặc có phân tích — LOO 0,0713 vs 0,0706 ✓; GTS 0,137 vs 0,148 (trong nhiễu, xem STATUS/D-017) |
| ✅ 3.2 | Cold-item eval cho 3.1 (KB4) | TV2 → 3.1 | Recall@20 cold ≫ ngẫu nhiên — 0,287 vs 0,062 ✓ (bản v1 đúng plan chỉ 0,068, xem D-017) |
| ✅ 3.3 | Augment CoSeRec-lite (crop/mask/reorder/substitute/insert) + bảng láng giềng | TV3 → 1.8 | unit test độ dài/mask (`tests/test_phase3.py`) |
| ✅ 3.4 | SASRec-CL (content emb, rating emb, loss mask, InfoNCE), tùy chọn gate `e_u` | TV3 → 3.3 | ≥ SASRec trên val, hoặc có ablation — LOO 0,207 vs 0,200 ✓; GTS 0,119 vs 0,124; gate `e_u` chưa làm (tùy chọn) |
| ✅ 3.5 | Nhánh 3: bộ lọc + nới lỏng, Rocchio, pop-prior, `recommend_cold` | TV2 | tiêu chí gốc "vượt Genre-Pop ở n_obs=0" ✗ (0,124 vs 0,155; cold-dev 0,137 vs 0,149, không cấu hình nào trong lưới 260 vượt) → **tiêu chí mới đã chốt (D-018)**: (i) luôn đủ K ✓ (test); (ii) w≈0 NDCG ≥ 95% Genre-Pop ✓ (≈99% trên cold-dev) + đường cong NDCG–Coverage báo cáo; (iii) đóng góp ở fusion kiểm ở Phase 4 (A10/A14). Mặc định `recommend_cold` λ=0,8 (D-020) |
| ✅ 3.6 | Đánh giá cold-user (n_obs 0/1/3/5) | TV2 → 3.5 | bảng KB1: `results/cold_user_ml-1m.csv` |
| ✅ 3.7 | Xuất `score(u,items)` + `topk` của 3 nhánh cho cả 3 stage (refit theo stage) | mỗi người | `artifacts/topk/{lightgcn_ca,sasrec_cl,content_rocchio}/{gts,loo}_{meta,val,test}.parquet`; file `_cand` làm ở 4.1 |
| ✅ 3.8 | **Feature freeze** các nhánh (cuối tuần 8) | [ALL] | D-021 (2026-12-19): 3 nhánh + cấu hình cố định; không làm gate `e_u` → A8 = N/A |

## Phase 4 – Fusion & reranking (tuần 9–10) → 3.7
| # | Việc | Người |
|---|---|---|
| ✅ 4.1 | Candidate union + đo candidate recall (D-022; `results/candidate_recall_ml-1m_{gts,loo}.csv`) | TV1 |
| 4.2 | Feature builder theo stage, test cấm feature tương lai/TMDB popularity | TV1 |
| 4.3 | LightGBM LambdaRank (train meta, chọn val) + Optuna | TV1 |
| 4.4 | Linear, Gated-Linear, RRF, router theo `n_u` | TV1 |
| 4.5 | Test shuffle-label (phải ≈ ngẫu nhiên) | TV1 |

Xong khi: LightGBM so với nhánh tốt nhất trên val có kết luận rõ ràng (nếu không hơn thì dùng Linear và ghi trung thực).

## Phase 5 – Giải thích LLM (tuần 10–11) → 4.3 (song song được với Phase 4 bằng dữ liệu giả)
| # | Việc | Người | Xong khi |
|---|---|---|---|
| 5.1 | `item_evidence.parquet` + evidence extractor | TV3 | |
| 5.2 | Prompt + JSON schema + llama.cpp/vLLM (Qwen 1.5B/3B) | TV3 | JSON hợp lệ ≥95% |
| 5.3 | Validator + template fallback | TV3 | `test_explain_validator` xanh; pass ≥90% |
| 5.4 | Sinh sẵn `explanations/*.jsonl` | TV3 → 4.3 | |

## Phase 6 – Test, ablation, demo, báo cáo (tuần 11–14)
| # | Việc | Người |
|---|---|---|
| 6.1 | Chạy ablation A1–A15 trên val | chia theo nhánh (A1–A4 TV2, A5–A9 TV3, A10–A15 TV1) |
| 6.2 | **Chạy test một lần** × 5 seed cấu hình chốt (tuần 12) | TV1 |
| 6.3 | Wilcoxon + Holm, bootstrap CI, bảng Head/Mid/Tail | TV1 |
| 6.4 | Đánh giá người cho giải thích (50 mẫu, 3 người chấm) | [ALL] |
| 6.5 | Streamlit 4 tab KB1–KB4 (+ logo/ghi chú TMDB) | TV3 |
| 6.6 | Báo cáo + slide + video demo | chương Dữ liệu/Thực nghiệm: TV1 · Mô hình: TV2+TV3 |

## Quyết định phát sinh từ EDA — ĐÃ CHỐT (DECISION.md D-006)
Giữ GTS 70/80/90 (dời mốc làm số user warm ở meta *giảm* còn 159–177). Reranker train trên meta với augmentation cắt lịch sử; LOO-3 là protocol song song đầy đủ 6,034 user; user mới hoàn toàn của GTS (natural_cold: 529/613/27) dùng cho đánh giá KB1.

## Việc còn mở của Phase 3
- D-018/D-019/D-020/D-021 đã chốt (2026-12-19): schema freeze (1.10) và feature freeze (3.8) xong. Tiêu chí 3.5(iii) (đóng góp ở fusion) kiểm ở Phase 4.
- Gate `e_u` (LSTUR, A8): quyết định không làm (D-021), A8 = N/A.

## Việc còn mở của Phase 1
- 1.4 (`ml-1m`) đã duyệt xong và chạy lại `make data DS=ml-1m` (đạt 99.79%, 26 tests pass); `ml-100k` không bắt buộc vì chỉ dùng để debug.
- **Schema freeze** (1.10, gồm D-009..D-014) đã được nhóm xác nhận 2026-12-19 (D-021). `src/recsys/data/loaders.py` sẽ triển khai ở đầu Phase 2 cùng `torch`.
