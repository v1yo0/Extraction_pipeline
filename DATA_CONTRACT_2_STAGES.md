# Hợp đồng dữ liệu hai stage

Đường CLI chạy PDF thô đi tuần tự **MinerU → Qwen 3.5 4B (text-only)**. Lỗi ở một trong hai stage làm dừng run; CLI ghi `run_failure.json` và giữ `questions.json=[]` khi thư mục output mới được tạo cho lượt chạy đó. Khi cả hai stage thành công, pipeline ghi candidate để duyệt và xuất bản nháp 9 trường. Đường `--candidate-file` đọc candidate đã đóng băng để xét phát hành, không xử lý lại PDF.

## Stage 1: MinerU

Mỗi run tạo `source.md`, `blocks.json`, `spans.json`, `extraction_audit.json`, `rawimg/` và `images/`. `rawimg/` giữ toàn bộ ảnh nguồn MinerU và ảnh crop hỗ trợ đọc phương án; `images/` giữ hình được dùng trong đề, phương án, mệnh đề hoặc lời giải, mỗi nội dung ảnh chỉ một bản. Field `images` của câu trỏ đến những hình tương ứng trong `images/`. `blocks.json` giữ ID block, trang, bbox, thứ tự đọc, loại, văn bản và asset. Parser tạo câu hỏi, phương án, mệnh đề, đáp án và lời giải có liên kết nguồn. `snapshots.stage1_mineru` đóng băng các trường văn bản trước khi Qwen sửa. Thiếu trang không trắng, block, span hoặc asset bắt buộc là lỗi run.

Nguồn có lời giải được ghép lời giải và ưu tiên đáp án có chứng cứ từ đó; bảng đáp án là nguồn đối chiếu. Nguồn không có lời giải giữ `solution: ""`, chỉ lấy đáp án từ bảng khi xác định được duy nhất và khớp mã đề nếu bảng có nhiều mã. Phụ lục chỉ chứa đáp án không tạo thêm câu hỏi. Khi đáp án thiếu hoặc mâu thuẫn, câu được gắn `review_issues` thay vì suy đoán. Quy tắc này áp dụng theo từng câu trong cùng PDF.

## Stage 2: Qwen

Qwen nhận **chỉ văn bản** từ MinerU và đoạn văn xuôi tham chiếu từ lớp text của đúng trang PDF gốc; ảnh không được gửi cho model. Lớp text PDF chỉ hỗ trợ xác nhận sửa chữ; công thức và cấu trúc toán giữ từ MinerU. Lượt hiệu đính đề xuất sửa lỗi OCR, dấu và khoảng trắng. Lời giải vượt context hoặc bị cắt output được chia chunk; mỗi chunk phải hợp schema và các chunk phải phân vùng liên tục, không chồng lấp. Nghi vấn thiếu nội dung được gắn `review_issues`. Với câu không có lời giải, request toàn câu bị cắt được thử lại bằng schema câu hỏi và phương án/mệnh đề, giữ `solution` rỗng. Một request độc lập phân loại topic và mức Bloom theo thao tác giải.

`snapshots.stage2_qwen` giữ phản hồi thô, kết quả áp dụng, tên model và trạng thái `applied`; `diffs.stage1_to_stage2` giữ thay đổi từng field hoặc chunk. Chỉ nhận sửa chữ căn chỉnh được; số, công thức, ảnh, nhãn và bố cục phải giữ từ MinerU. Từ đảo nghĩa như lớn/nhỏ, đúng/sai chỉ được sửa khi lỗi OCR được lớp text PDF xác nhận. Trường không căn chỉnh được giữ giá trị MinerU và gắn `review_issues`. Lỗi API, JSON hoặc schema làm dừng run.

## Artifact và phát hành

- `candidate_questions.json`: dữ liệu câu hỏi, `snapshots.stage1_mineru`, `snapshots.stage2_qwen`, `diffs.stage1_to_stage2` và cảnh báo; chỉ tạo khi run thành công.
- `questions.json`: run thành công xuất đủ câu hỏi theo schema 9 trường, kể cả khi chưa duyệt nguồn; `manifest.json` đánh dấu `draft_export=true` và `publication_ready=false` cho bản cần rà soát. Khi lỗi stage, file giữ `[]`.
- `audit.json`: kiểm tra hiệu đính Qwen, bất biến nội dung và cảnh báo từng câu.
- `provenance.jsonl`: trang, block ID, span, chứng cứ đáp án và hash canonical của hai snapshot.
- `source.md`, `blocks.json`, `spans.json`, `extraction_audit.json`, `images/`: artifact nguồn từ MinerU.
- `manifest.json`, `quality.json`: tính toàn vẹn và chất lượng của run. `profile.json` chỉ được tạo khi bật `--profile` và không nằm trong `manifest.artifact_sha256`.

`question_reviews` không sửa trực tiếp raw run hoặc âm thầm thay snapshot/diff của model. Sửa tay cần một candidate riêng và giữ cảnh báo validator để reviewer xử lý tường minh.

## Chạy nhiều PDF

Khi đầu vào CLI là thư mục, pipeline tìm PDF đệ quy và giữ đường dẫn tương đối của từng file dưới thư mục output. Lỗi của một PDF chỉ làm lượt đó thất bại: thư mục của file lỗi ghi `run_failure.json` và `questions.json=[]`, còn các PDF tiếp theo vẫn được xử lý. `batch_summary.json` ở thư mục output gốc được cập nhật sau từng file với trạng thái `pending`, `completed`, `failed` hoặc `skipped`. Mã thoát cuối batch là `1` nếu có file lỗi. Chạy lại cùng output bỏ qua file đã có manifest hoàn tất và thử lại file lỗi trong thư mục attempt mới, không ghi đè artifact cũ.
