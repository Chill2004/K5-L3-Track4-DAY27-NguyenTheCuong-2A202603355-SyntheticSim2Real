# Báo cáo Lab Day 27 · Dữ liệu tổng hợp và Sim-to-Real cho ca hiếm

- **MSHV:** 2A202603355
- **Họ và tên:** Nguyễn Thế Cường
- **Lớp (L3/L4):** L3

## 1. Dự đoán

Điền 5 dự đoán **trước khi** chạy `python run.py all` (kiểm tra bằng `python run.py check CP0`):

| # | Câu hỏi | Dự đoán |
|---|---|---|
| 1 | Khi chia tập ngẫu nhiên theo từng khung hình thay vì theo cảnh video (`scene_id`), Recall nhóm đêm mưa trên tập kiểm định sẽ thay đổi theo chiều nào và vì sao? | Tăng ảo mạnh (dự đoán +20 đến +35 điểm %). Các khung liền kề của cùng một cảnh gần như giống nhau, nên khi một phần nằm ở train và phần còn lại ở val thì model chỉ cần "nhớ" cảnh chứ không cần tổng quát hoá. Ca đêm mưa ít cảnh nên bị thổi phồng nặng nhất. |
| 2 | Nếu trộn thẳng lô dữ liệu AI sinh (`gen_pool`) chưa qua kiểm chứng nhãn vào tập huấn luyện, chuyện gì xảy ra với Recall đêm mưa và ban ngày? | Recall đêm mưa gần như không tăng, thậm chí giảm, vì các mẫu vật ma mang nhãn 0 nhưng đặc trưng dương dạy model sai ranh giới. Ban ngày cũng tụt (nhất là F1) vì nhãn nhiễu và sim lệch thang đo làm lệch ngưỡng quyết định. |
| 3 | Lặp lại (oversample) 24 khung đêm mưa thật lên 15 lần có mang lại lượng thông tin tương đương 360 mẫu mới độc lập không? | Không. Các bản lặp không thêm thông tin mới; ESS Kish sẽ thấp hơn nhiều so với số lượt danh nghĩa (dự đoán chỉ khoảng 1/4 đến 1/3). Model dễ học thuộc vài khung cụ thể, recall đêm mưa tăng ít và có giới hạn. |
| 4 | Trong hai cách sửa dữ liệu 3D Simulator: thêm nhiễu thật rộng (rớt tín hiệu 78 %, nhiễu biên độ ±340 %) hay thêm nhiễu khớp thống kê của log đêm mưa thật chưa gán nhãn, cách nào cho kết quả tốt hơn trên dữ liệu thật? | Nhiễu khớp thống kê (Targeted DR) tốt hơn rõ rệt. Nhiễu quá rộng phá huỷ tín hiệu phân biệt người/xe nên model gần như bỏ qua dữ liệu sim; còn Targeted DR đưa sim về đúng miền thật (cùng mean/std, cùng tỷ lệ rớt tín hiệu). |
| 5 | Khi tăng tỷ lệ dữ liệu tổng hợp sạch `α` lên rất cao (85 %), chỉ số nào sẽ cảnh báo hiện tượng quên nhóm cũ (catastrophic forgetting) trên tập kiểm định thật? | F1 (và recall, precision) của lát cắt `day_clear` trên tập kiểm định thật sẽ tụt rõ, kéo theo `macro_recall` giảm, trong khi recall đêm mưa vẫn cao. Đây là tín hiệu cảnh báo mà điểm tổng hoặc điểm trên tập test sinh không cho thấy. |

## 2. Kiểm toán ban đầu và rò rỉ cảnh (CP1)

- Recall `v1` khi chia đúng theo cảnh (`honest_split`): ban ngày `day_clear` = 0.956, đêm mưa `night_rain` = 0.567, `macro_recall` = 0.849.
- Recall `v1` khi chia sai theo khung (`leaky_split`): đêm mưa `night_rain` = 0.955, độ thổi phồng `optimism_gap` = +0.388 (+38.8 điểm %).
- Giải thích ngắn gọn vì sao điểm tổng (`overall`) và bản chia sai theo khung che khuất sự cố đêm mưa (đối chiếu `results/fig_cp1_slices.png`): Recall tổng của bản chia đúng vẫn là 0.876 vì `day_clear` chiếm 360/612 mẫu val và đạt 0.956, nên nhóm đêm mưa (120 mẫu, recall 0.567) bị "pha loãng". Với bản chia sai, `check_scene_leakage` cho thấy 216 cảnh dùng chung giữa train và val và 100 % khung val (432/432) thuộc cảnh đã thấy khi train. Model chỉ cần nhận lại cảnh cũ nên recall đêm mưa nhảy lên 0.955, `macro_recall` lên 0.973, che hoàn toàn điểm yếu thực tế. Biểu đồ lát cắt cho thấy khoảng cách lớn nhất đúng ở cột `night_rain`, còn các lát cắt ban ngày gần như không đổi.

## 3. Phễu làm sạch dữ liệu AI sinh và cỡ mẫu hiệu dụng (CP2–CP3)

| Giai đoạn | Số mẫu còn lại / bị loại | Nhận xét từ `results/cp2_label_trust.json` & `cp3_curation.json` |
|---|---|---|
| Tổng mẫu `gen_pool` ban đầu | 640 | 640 mẫu đêm mưa AI sinh, chưa qua kiểm chứng |
| Bị loại do ảo giác thiếu vật / lệch hộp / vật ma | Loại 215 (thiếu vật 71, lệch hộp 71, vật ma 73), còn 425 (giữ 66.4 %) | Precision mẫu sạch trên tập kiểm tay = 1.000 (39/39 mẫu giữ lại đều sạch; tỷ lệ loại đúng mẫu bẩn = 1.000) |
| Bị loại do rò rỉ tập kiểm định & trùng lặp | Loại 105 (rò rỉ val 18, gần trùng 87), còn 320; chọn theo ngân sách bất định còn 140 | 18 mẫu có cosine ≥ 0.95 với val thật: nếu giữ, điểm val bị thổi phồng giống CP1. 87 mẫu gần trùng chỉ làm tăng trọng số giả mà không thêm thông tin |
| Cỡ mẫu hiệu dụng `ESS` khi oversample ×15 | ESS = 215.3 | So với số lượt danh nghĩa = 852 (672 khung thường + 12 khung đêm mưa × 15): ESS chỉ bằng 25.3 % số lượt; 852 mẫu mới độc lập sẽ có ESS = 852 |

- Vì sao oversample bị trần ESS: lặp lại 12 khung đêm mưa thật 15 lần tạo 180 lượt nhưng `Σw²` tăng theo bình phương trọng số (12 × 225 = 2700), nên ESS gần như bị 12 khung đó chặn trên. Ở CP5, cấu hình `real_oversample_15x` cùng ngân sách chỉ đưa recall đêm mưa từ 0.567 lên 0.750, thấp hơn nhiều so với 0.967 khi dùng dữ liệu tổng hợp đã lọc.

## 4. Thu hẹp khoảng cách Sim-to-Real (CP4)

- Tỷ lệ rớt tín hiệu cảm biến ước lượng từ log đêm mưa chưa gán nhãn `dropout_p` = 0.246, khoảng cách chuẩn L2 `mean_l2_gap` = 9.23 (trước đó đã loại 13/420 khung sim lỗi render: 9 NaN/Inf, 4 gai |x| > 20).
- Đối chiếu Recall đêm mưa và ban ngày của 4 cấu hình trong `results/cp4_sim_adapt.json` (`real_only`, `raw_sim`, `wide_dr`, `targeted_dr`):

| Cấu hình | Recall đêm mưa | Recall ban ngày | F1 ban ngày | Macro recall |
|---|---|---|---|---|
| `real_only` | 0.567 | 0.956 | 0.964 | 0.849 |
| `raw_sim` | 0.533 | 0.506 | 0.585 | 0.714 |
| `wide_dr` | 0.633 | 0.928 | 0.938 | 0.858 |
| `targeted_dr` | **0.950** | 0.911 | 0.934 | **0.933** |

  - `raw_sim` thất bại nặng nhất: đặc trưng sim lệch thang đo (gap L2 = 9.23, một số kênh bị phóng đại hoặc co lại) và không có vùng rớt tín hiệu. Model học ranh giới trên miền sim, đem sang miền thật thì lệch hẳn ngưỡng: recall ban ngày rơi từ 0.956 xuống 0.506 và đêm mưa còn tệ hơn `real_only`.
  - `wide_dr` (rớt 78 %, biên độ ±340 %) có giúp chống lệch thang đo nên ban ngày được giữ, nhưng nhiễu quá rộng xoá gần hết tín hiệu phân biệt. Sim trở thành nhiễu gần như vô nghĩa nên đêm mưa chỉ tăng +6.7 điểm %.
  - `targeted_dr` căn từng kênh theo mean/std của phần tín hiệu còn sống trong log thật rồi rớt đúng 24.6 %, nên sim nằm đúng miền thật: đêm mưa tăng +38.3 điểm % so với `real_only` (+41.7 so với `raw_sim`), đổi lại F1 ban ngày giảm khoảng 3 điểm %.

## 5. Quyết định tỷ lệ trộn, hiệu chuẩn ngưỡng và bàn giao `det-v2` (CP5)

- Tỷ lệ trộn được chọn `α*` = 0.30; các tỷ lệ bị loại do vi phạm ngưỡng bảo vệ (`max_day_drop = 4,0 %`, F1 ban ngày tối thiểu 0.924): 0.45, 0.65, 0.85. Ở α = 0.45, F1 ban ngày 0.927 vẫn qua ngưỡng nhưng recall ban ngày 0.911 thấp hơn mức tối thiểu 0.916 nên bị loại. Ở α = 0.65 và 0.85, F1 ban ngày sập xuống 0.888 và 0.852.
- Ngưỡng quyết định tối ưu sau hiệu chuẩn `calibrated_threshold` = 0.50 (FPR ban ngày = 0.050, vừa đúng giới hạn 5 %; F1 đêm mưa = 0.967), sai số hiệu chuẩn `ECE` = 0.028.
- So sánh ở cùng ngân sách huấn luyện trên tập kiểm định thật (`results/cp5_mixing.json`):
  - `v1` (`α = 0`): đêm mưa = 0.567, F1 ban ngày = 0.964.
  - Trộn bừa chưa lọc (`α = 0,30`): đêm mưa = 0.483, F1 ban ngày = 0.738.
  - `det-v2` đã lọc + Targeted DR tại `α*`: đêm mưa = 0.967, F1 ban ngày = 0.935.
- Vì sao đường chấm trên tập kiểm tra có lẫn ảnh sinh (`corrupted_synth_test_recall` trong `fig_cp5_mixing.png`) lại dẫn tới quyết định sai nếu dùng làm thước đo phát hành? Tập test này có 80 % là mẫu tổng hợp lấy từ chính kho dùng để huấn luyện, nên điểm đo việc model khớp với dữ liệu sinh chứ không đo trên đường thật. Đường cong tăng đơn điệu từ 0.635 (α = 0) lên 0.966 (α = 0.65–0.85), tức sẽ "khuyên" chọn α cao nhất. Trong khi đó, trên val thật, α = 0.85 làm F1 ban ngày sập từ 0.964 xuống 0.852 (−11.2 điểm %) và recall ban ngày còn 0.844: đúng hiện tượng quên nhóm cũ. Quyết định phát hành vì vậy phải đo trên dữ liệu thật, chia theo cảnh, có ràng buộc nhóm bảo vệ `day_clear`.
- Bốn lỗi cài sẵn `B1`, `B2`, `B3`, `B4` đã tìm thấy ở đâu và gây hậu quả gì nếu không sửa?
  - **B1** (`audit.optimism_gap`): tính `honest − leaky` nên ra −0.388 thay vì +0.388. Báo cáo sẽ nói chia theo khung làm *giảm* điểm, che mất rò rỉ cảnh.
  - **B2** (`label_trust.box_area`): hộp có `x2 < x1` và `y2 < y1` cho diện tích dương do nhân hai số âm. Hộp giao của hai hộp rời nhau sẽ có "diện tích giao" dương, nên IoU của mẫu lệch hộp bị thổi phồng và hộp rỗng `[-1,-1,-1,-1]` không bị coi là thiếu vật; nhãn ảo giác lọt qua cổng Label Trust.
  - **B3** (`sim_adapt.channel_mean_std`): gộp mean/std của mọi kênh thành một số. Targeted DR sẽ không chuẩn hoá được từng kênh bị phóng đại hoặc co lại, nên khoảng cách Sim-to-Real còn nguyên và lợi ích +38 điểm % ở CP4 biến mất.
  - **B4** (`mixing.expected_calibration_error`): lấy trung bình đều qua các bin thay vì trọng số `n_b/N`. Một bin thưa có sai số lớn sẽ thổi phồng ECE (ví dụ kiểm thử: 0.55 thay vì 0.23), dẫn tới đánh giá sai mức hiệu chuẩn của ứng viên.

## 6. Đối chiếu dự đoán và đề xuất cho Buổi 13

- Đối chiếu 5 dự đoán ở mục 1 với kết quả sau khi chạy `python run.py all`:
  - **Dự đoán 1: đúng chiều, lệch biên độ.** Chiều tăng ảo đúng, nhưng biên độ +38.8 điểm % lớn hơn khoảng 20–35 đã dự đoán, vì 100 % khung val của bản chia sai thuộc cảnh đã có trong train (216 cảnh dùng chung).
  - **Dự đoán 2: đúng.** Trộn bừa α = 0.30 làm đêm mưa *giảm* từ 0.567 xuống 0.483 và F1 ban ngày giảm từ 0.964 xuống 0.738. Phần sụt ban ngày lớn hơn dự kiến vì sim thô lệch thang đo cộng thêm vào nhãn ảo giác.
  - **Dự đoán 3: đúng.** Trên dữ liệu của mình chỉ có 12 khung đêm mưa thật ở train (không phải 24). ESS = 215 so với 852 lượt danh nghĩa (khoảng 1/4), và recall đêm mưa chỉ lên 0.750.
  - **Dự đoán 4: đúng.** Targeted DR đạt 0.950 so với 0.633 của `wide_dr`.
  - **Dự đoán 5: đúng.** Ở α = 0.85, F1 ban ngày còn 0.852, recall ban ngày 0.844, `macro_recall` giảm từ 0.940 (α = 0.3) xuống 0.894, trong khi recall đêm mưa vẫn 0.983.
- Đề xuất bước kiểm định tiếp theo ở Buổi 13 (Day 28) trước khi phát hành `det-v2`:
  1. Phát lại log (log replay) trên các cảnh đêm mưa thật *mới*, không trùng `scene_id` với train và val, để kiểm tra recall 0.967 có giữ được không. Val đêm mưa hiện chỉ có 120 khung, nên khoảng tin cậy còn rộng.
  2. Đặt cổng phát hành theo lát cắt: F1 `day_clear` không tụt quá 4 điểm %, và FPR ban ngày ≤ 5 %. FPR ban ngày hiện đang đúng biên 0.050, nên cần theo dõi chặt báo động giả trong kiểm thử vòng kín.
  3. Theo dõi `night_clear`: precision tụt từ 0.900 xuống 0.844 sau khi trộn, dù không phải nhóm mục tiêu.
  4. Kiểm tra lại ECE theo từng lát cắt và đặt shadow mode / canary trước khi thay hoàn toàn `det-v1`.
