# Hợp đồng dữ liệu ba giai đoạn bắt buộc

Đường chạy PDF thô đi tuần tự **MinerU → ViT5 → Qwen**. Một giai đoạn lỗi làm dừng run, ghi `run_failure.json` và giữ `questions.json=[]`. Chỉ khi cả ba giai đoạn thành công mới ghi candidate để duyệt. Đường `--candidate-file` đọc một candidate đã đóng băng để xét phát hành, không xử lý lại PDF.

## Stage 1: MinerU

Mỗi run mới tạo `source.md`, `blocks.json`, `spans.json`, `extraction_audit.json` và `images/`. `blocks.json` giữ `block_id`, trang, bbox, thứ tự đọc, loại, văn bản và asset. Không dùng nguồn ở run trước hoặc lớp chữ PDF để tạo nội dung thay MinerU. Thiếu trang không trắng, block, span hoặc asset bắt buộc là lỗi run.

## Stage 2: ViT5

Checkpoint mặc định là `bmd1905/vietnamese-correction-v2`. `snapshots.stage1_mineru` lưu nội dung trước sửa và liên kết nguồn; `snapshots.stage2_vietnamese` lưu nội dung sau sửa, raw output, model, thiết bị thực tế và trạng thái `applied`. `diffs.stage1_to_stage2` ghi trước/sau cho câu hỏi, từng phương án hoặc mệnh đề và lời giải. LaTeX, bảng, ảnh, nhãn và số độc lập được bảo vệ; thiếu hoặc sai placeholder, giá trị hay vị trí số làm dừng run. Cờ `--vi-device auto|cuda|cpu` chọn thiết bị trước khi nạp model; lỗi GPU không tự chuyển sang CPU.

## Stage 3: Qwen

Qwen nhận các trường văn bản Stage 2 và đoạn chữ tham chiếu từ lớp text của đúng trang PDF gốc, không nhận lại toàn bộ block OCR. Lớp text PDF chỉ hỗ trợ xác nhận văn xuôi; công thức vẫn lấy từ MinerU/ViT5. Lượt hiệu đính chỉ đề xuất sửa chữ/dấu tiếng Việt. Lời giải vượt context hoặc bị cắt output được chia chunk; mỗi chunk phải hợp schema và đủ phân vùng. Sau đó một request độc lập phân loại topic và Bloom theo thao tác giải, không theo việc hiệu đính OCR. Bộ quy tắc chứng cứ đặt mức Bloom tối thiểu cho bài cần tính toán hoặc đọc bảng/đồ thị. `snapshots.stage3_qwen` giữ raw output, kết quả áp dụng, model và trạng thái `applied`; `diffs.stage2_to_stage3` giữ diff từng field/chunk. Kết quả áp dụng chỉ nhận các sửa chữ căn chỉnh được; số, công thức, ảnh, nhãn và bố cục giữ từ Stage 2. Từ đảo nghĩa như lớn/nhỏ, đúng/sai không được thay, trừ khi từ Stage 2 bị OCR hỏng và lớp text PDF xác nhận từ sửa. Trường không căn chỉnh được giữ từ Stage 2 và gắn review issue. API, JSON hoặc schema nội dung lỗi làm dừng run; cảnh báo sai lệch nội dung được giữ cho reviewer.

## Artifact và phát hành (Cấu trúc tinh giản)

- `images/`: hình ảnh, bảng biểu trích xuất từ PDF gốc bởi MinerU phục vụ câu hỏi và lời giải.
- `candidate_questions.json`: đề, phương án, đáp án, lời giải, topic, cognitive_level cùng snapshot và diffs chi tiết từng trường của ba stage; chỉ tạo khi run thành công.
- `questions.json`: luôn `[]` ở run raw. Chỉ đường duyệt candidate đóng băng có đủ chứng cứ và gate mới phát hành dữ liệu final (9 trường dữ liệu cốt lõi).
- `audit.json`: SHA-256 nguồn, model, endpoint, thiết bị thực tế, số request, token, thời gian và cảnh báo.
- `provenance.jsonl`: block ID, trang, span, chứng cứ/nguồn đáp án và hash canonical của từng snapshot.
- `source.md`, `blocks.json`, `spans.json`, `extraction_audit.json`: artifact cấu trúc và IR từ MinerU.
- `manifest.json`, `quality.json`, `profile.json`: manifest cam kết run, kiểm định chất lượng và profile đo đạc tài nguyên.
*(Đã loại bỏ hoàn toàn các thành phần hiển thị web/HTML review.html, review_preview.html và crops/)*.

`question_reviews` không được dùng để sửa trực tiếp raw run hoặc âm thầm thay snapshot/diff của model. Mọi sửa tay phải được đóng băng thành một candidate riêng và giữ cảnh báo validator để reviewer xử lý tường minh.
