# Phần mở rộng (Stretch) · Lab Day 27

MSHV `2A202603355`. Chạy lại bằng `python stretch/tune_trust.py` và `python stretch/hard_mining.py` (sau `python run.py gen-data`).

## ST1 · Tự chọn ngưỡng Label Trust từ tập kiểm tay (`stretch/tune_trust.py`)

- **Cách làm:**
  - Quét lưới `min_iou × min_score ∈ [0.30, 0.90]` (bước 0.05, 169 cặp), `max_ghosts = 0`.
  - Với mỗi cặp, chạy `filter_label_trust` rồi `audit_filter_quality` trên 60 mẫu kiểm tay.
  - Chỉ giữ cặp có `clean_precision_kept >= 0.98`, chọn cặp giữ được nhiều mẫu nhất trên toàn `gen_pool` (hoà → precision cao hơn → gần mặc định hơn). Hàm dò: `starter/label_trust.py::tune_trust_thresholds`.
  - Sau đó chạy lại đúng pipeline CP5 (cùng ngân sách, Targeted DR, `max_day_drop = 0.04`) với ngưỡng mặc định và ngưỡng đã dò.
- **Kết quả** (`results/stretch_st1_tune_trust.json`):

| Cấu hình | min_iou | min_score | Mẫu giữ (Label Trust) | Sau khử rò rỉ/trùng | Precision kiểm tay | α* | Recall NR tại α* | Recall NR tại α = 0.30 |
|---|---|---|---|---|---|---|---|---|
| Mặc định | 0.60 | 0.55 | 425 / 640 | 320 | 1.000 (39/39) | 0.30 | 0.967 | 0.967 |
| Đã dò | 0.60 | 0.55 | 425 / 640 | 320 | 1.000 (39/39) | 0.30 | 0.967 | 0.967 |

- **Nhận xét:**
  - Trên dữ liệu MSHV này, **cả 169/169 cặp ngưỡng** đều đạt precision 1.0 và giữ đúng 425 mẫu, nên tiêu chí hoà chọn lại cặp mặc định và Δ recall đêm mưa = +0.000.
  - Nguyên nhân là ba loại lỗi nhãn tách bạch hoàn toàn với mẫu sạch:
    - Mẫu thiếu vật có điểm verifier ≤ 0.35 và hộp `[-1,-1,-1,-1]`, nên luôn bị cổng diện tích loại.
    - Mẫu lệch hộp có IoU dưới 0.30.
    - Mẫu vật ma bị bắt bởi `ghost_count`, không phụ thuộc hai ngưỡng.
  - Nghĩa là ngưỡng mặc định đã nằm trong một "vùng an toàn" rất rộng. Giá trị của ST1 ở đây là **xác nhận độ bền** (thay ngưỡng ±0.3 không đổi kết quả) chứ không phải tăng recall.
  - Trên các gói khó hơn (nhiễu nhãn chồng lấn điểm verifier), ràng buộc precision ≥ 0.98 mới thực sự có tác dụng. Vì thế trong `build_v2_recipe` em dùng cùng hàm này nhưng **chỉ cho phép siết ngưỡng**, để tránh nới lỏng dựa trên 60 mẫu kiểm tay.

## ST2 · Hard-Example Curation 50 % (`stretch/hard_mining.py`)

- **Cách làm:**
  - Kho tổng hợp đã làm sạch giống CP5: 320 mẫu gen sau lọc + 407 mẫu sim sau Targeted DR = 727 mẫu.
  - `det-v1` (chỉ dữ liệu thật) chấm `p` cho từng mẫu.
  - *Hard-mining* giữ 363 mẫu (50 %) có `|p − 0.5|` nhỏ nhất; *random* giữ 363 mẫu ngẫu nhiên (trung bình 5 seed).
  - Quét α như `run.py` ở cùng ngân sách tổng trọng số, đối chiếu thêm với toàn bộ kho.
- **Kết quả** (`results/stretch_st2_hard_mining.json`, `results/fig_st2_hard_mining.png`):

| α | NR recall hard 50 % | NR recall random 50 % | NR recall toàn kho | DC F1 hard 50 % | DC F1 random 50 % |
|---|---|---|---|---|---|
| 0.00 | 0.567 | 0.567 | 0.567 | 0.964 | 0.964 |
| 0.10 | 0.833 | 0.837 | 0.850 | 0.946 | 0.944 |
| 0.20 | 0.883 | 0.930 | 0.933 | 0.935 | 0.937 |
| 0.30 | 0.933 | 0.960 | 0.967 | 0.941 | 0.933 |
| 0.45 | 0.967 | 0.967 | 0.967 | 0.932 | 0.917 |
| 0.65 | 0.967 | 0.967 | 0.967 | 0.909 | 0.889 |
| 0.85 | 0.967 | 0.980 | 0.983 | 0.869 | 0.854 |

| Lựa chọn (max_day_drop = 0.04) | α* | NR recall | DC F1 |
|---|---|---|---|
| Hard-mining 50 % | 0.45 | 0.967 | 0.932 |
| Random 50 % | 0.30 | 0.960 | 0.933 |
| Toàn kho | 0.30 | 0.967 | 0.935 |

- **Nhận xét:**
  - Hard-mining thực sự chọn mẫu gần biên: `|p − 0.5|` trung bình 0.146, so với 0.271 của toàn kho; cân bằng lớp gần như giữ nguyên (51.5 % dương so với 50.1 %).
  - **Ở α thấp (0.1–0.3), hard-mining kém hơn random** (NR 0.883 so với 0.930 tại α = 0.2; trung bình NR trên các α > 0 là 0.925 so với 0.940). Mẫu gần biên của `v1` là những mẫu đêm mưa "khó"/mơ hồ, nên chúng ít mang tín hiệu điển hình mà model đang thiếu (`v1` chỉ có 12 khung đêm mưa thật). Vì vậy cần trọng số tổng hợp lớn hơn mới kéo được ranh giới.
  - **Ở α cao, hard-mining ít gây hại cho ban ngày hơn** (DC F1 0.932 so với 0.917 tại α = 0.45; 0.909 so với 0.889 tại α = 0.65). Vì thế α = 0.45 vẫn qua ràng buộc bảo vệ và đạt cùng NR 0.967 như toàn kho.
  - **Kết luận:** với cùng ngân sách 50 %, hard-mining không thắng random về recall đêm mưa trên dữ liệu này, nhưng cho đường cong "an toàn" hơn với `day_clear` khi đẩy α cao. Dùng cả kho đã làm sạch vẫn tốt nhất (NR 0.967 tại α = 0.30 với DC F1 0.935). Hard-mining đáng dùng khi ngân sách gán nhãn/huấn luyện thật sự bị giới hạn và nhóm ban ngày rất nhạy với báo động giả.
