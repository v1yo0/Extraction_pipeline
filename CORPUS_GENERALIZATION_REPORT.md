# Kiểm kê và tổng quát hóa pipeline

## Phạm vi lần kiểm kê trước

Đây là kết quả lịch sử trên 288 PDF, không phải kết quả của toàn bộ thư mục `Data` hiện tại (764 PDF). Các artifact `output/corpus_audit.json` và `output/stage1_probe_108_ocr` được nêu bên dưới hiện không có trong workspace này; cần chạy lại để xác minh số liệu và truy vết từng file.

- Đã mở và đọc text layer của toàn bộ 288 PDF trong `Data`: 161 mock 2025, 117 mock 2026, 5 official 2025 và 5 official 2026. Báo cáo từng file ở `output/corpus_audit.json`.
- 270/288 PDF cho phép parser nhận đủ 22 câu theo cấu trúc 12–4–6 trực tiếp từ text layer. Đây là kiểm tra cấu trúc, chưa xác nhận nội dung toán, đáp án hay lời giải.
- 18 PDF còn lại có lỗi cấu trúc trong text layer hoặc thiếu câu trong phần đề; xem `parsed_parts` và `structure_issues` của từng file. Không suy diễn câu còn thiếu từ lời giải.
- Đã chạy MinerU OCR trên `Data/2026/OfficialTestPaper2026/Testcode_108.pdf`: Stage 1 nhận 22 câu, phân bố 12–4–6, và báo `missing_solution_section`. Artifact thử nghiệm ở `output/stage1_probe_108_ocr`.

## Thay đổi trong pipeline

- ID tài liệu dựa vào SHA-256 của nội dung PDF, không còn dựa vào tên file, thư mục, tỉnh, năm hay mã đề.
- Parser nhận tiêu đề phần có số La Mã đứng trước, tiêu đề dính vào footer, nhãn câu có bullet, nhãn dính vào công thức hoặc sau dấu hỏi. Số câu liên tục được chuyển thành số nội bộ theo khoảng ghi trong tiêu đề và giữ lại `source_question_number` để đối chiếu PDF.
- Khoảng số câu ghi trong tiêu đề được dùng làm kiểm tra bao phủ. Nếu thiếu câu cuối phần, Stage 1 chặn xử lý tốn tài nguyên thay vì bỏ sót âm thầm.
- File thiếu lời giải vẫn có thể tạo candidate; cổng xuất bản giữ đóng. Cổng xuất bản không tự gán `source_review_complete = true`.

## Giới hạn kiểm chứng

Lần lập báo cáo đã chạy 131 bài kiểm thử. Bộ kiểm thử hiện tại có 144 bài và đều đạt khi chạy `python -m pytest Extraction_pipeline -q` vào ngày 10/11/2026. Chưa chạy MinerU OCR và Qwen toàn trình trên toàn bộ 764 PDF hiện có; từng file cần được xử lý OCR và rà soát trước khi khẳng định tỷ lệ xuất bản thành công. Text layer của PDF không phải là output MinerU, nên số 270/288 chỉ phản ánh khả năng nhận diện cấu trúc từ nguồn trực tiếp ở lần kiểm kê trước.
