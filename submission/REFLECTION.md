# Phản tư và khai báo sử dụng AI · Lab Day 27

## 1. Khai báo sử dụng công cụ AI

- Công cụ đã dùng (ghi `Không sử dụng` nếu tự làm hoàn toàn): Claude Code (trợ lý AI lập trình của Anthropic) chạy trong VS Code.
- Mục đích sử dụng (giải thích khái niệm, gợi ý cú pháp NumPy, rà lỗi test...): AI đọc tài liệu lab (README, GUIDE, docstring, `tests/`, `evaluate.py`), rồi hỗ trợ viết và sửa mã cho các TODO trong `starter/`, sửa 4 lỗi B1–B4, viết thử thách mở `build_v2_recipe` và hai script mở rộng `stretch/tune_trust.py`, `stretch/hard_mining.py`. AI cũng soạn nháp `REPORT.md` và `STRETCH.md` từ các tệp JSON trong `results/`. Em tự chạy toàn bộ lệnh (`check CP1–CP5`, `run.py all`, `evaluate.py`, hai script stretch), đọc lại từng hàm để hiểu và tự giải thích được khi vấn đáp, và đối chiếu số liệu trong báo cáo với `results/*.json`.

## 2. Kiểm chứng độc lập

- Nêu ít nhất một kết quả hoặc đoạn mã bạn đã tự kiểm chứng bằng số đo / test (và nếu công cụ AI từng gợi ý sai, nêu rõ chỗ sai và cách phát hiện):
  - **Kiểm chứng bằng test và máy chấm:** `python run.py check CP1` … `CP5` đều `ĐẠT` (18 test), `python evaluate.py` đạt 70.0/70.0 trên P1, P2. Riêng B4 có ca kiểm thử 9 mẫu p = 0.85 và 1 mẫu p = 0.05 (đều y = 1). Tính tay ECE có trọng số: 0.9 × 0.15 + 0.1 × 0.95 = 0.23, khớp kết quả 0.2300; bản lỗi lấy trung bình đều sẽ ra (0.15 + 0.95)/2 = 0.55.
  - **Kiểm chứng ESS bằng tay:** `cp3_curation.json` báo 852 lượt danh nghĩa và ESS = 215.27. Giải ngược ra 672 khung thường + 12 khung đêm mưa × 15: (672 + 180)² / (672 + 12 × 225) = 725904 / 3372 = 215.27, khớp. Từ đó em phát hiện dữ liệu MSHV của mình chỉ có 12 khung đêm mưa ở train, không phải 24 như câu hỏi mẫu, và đã ghi rõ điều này trong báo cáo.
  - **Chỗ phải đọc kỹ thay vì tin ngay:** lúc đầu em nghĩ α = 0.45 bị loại vì F1 ban ngày. Kiểm tra lại thì F1 = 0.927 vẫn trên mức tối thiểu 0.924; lý do thật là recall ban ngày 0.911 < 0.916. `select_mix_ratio` bảo vệ đồng thời cả F1 lẫn recall.
  - **Kết quả bonus không như kỳ vọng:** ST1 (dò ngưỡng Label Trust) không cải thiện gì. Trên dữ liệu của em, cả 169 cặp ngưỡng đều giữ đúng 425 mẫu với precision kiểm tay 1.0, vì điểm verifier của mẫu thiếu vật ≤ 0.35 và hộp rỗng luôn bị loại theo diện tích. Em giữ nguyên kết luận "không cải thiện" thay vì chỉnh tham số cho đẹp số.
