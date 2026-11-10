# Pipeline trích xuất đề thi Toán THPT (Automated 2-Stage Extraction Pipeline)

Pipeline xử lý đề thi Toán THPT từ PDF thô sang JSON 9 trường theo quy trình: **MinerU OCR → Qwen 3.5 4B text-only hiệu đính & phân loại → kiểm định cấu trúc, nguồn và xuất bản**.

Mỗi lượt chạy thành công lưu câu hỏi trích xuất vào `candidate_questions.json` cùng bằng chứng trong `provenance.jsonl`, đồng thời xuất dữ liệu 9 trường vào `questions.json`. Khi chưa qua cổng kiểm định hoặc chưa duyệt nguồn, `manifest.json` ghi `draft_export=true` và `publication_ready=false`; cần đối chiếu `candidate_questions.json` và `quality.json` trước khi dùng dữ liệu.

## Hai dạng đề được xử lý

Pipeline xác định sự hiện diện của lời giải theo từng câu, vì một PDF có thể chứa cả câu có lời giải và câu chỉ có đáp án.

| Dạng nguồn | Cách lấy đáp án và lời giải | Khi nguồn không đủ rõ |
| :--- | :--- | :--- |
| **Đề có lời giải** | Ghép lời giải với câu tương ứng và ưu tiên đáp án có chứng cứ trong lời giải; đối chiếu bảng đáp án nếu có. `solution` giữ nội dung lời giải từ nguồn sau hiệu đính. Lời giải dài được chia thành các đoạn để Qwen xử lý. | Đáp án mâu thuẫn với bảng hoặc lời giải không ghép chắc chắn được sẽ có cảnh báo để rà soát. |
| **Đề không có lời giải** | Giữ `solution: ""`. Chỉ nhận đáp án từ bảng đáp án/phụ lục khi xác định được duy nhất; nếu bảng có nhiều mã đề thì phải khớp mã in trên đề. Phụ lục đáp án không được nhận nhầm thành câu hỏi mới. Qwen hiệu đính câu hỏi và phương án/mệnh đề, không tự tạo lời giải. | Đáp án thiếu, trùng hoặc mơ hồ được để trống và gắn `review_issues`; pipeline vẫn có thể tạo candidate để người đọc rà soát. |

Cả hai dạng đều đi qua cùng hai stage MinerU → Qwen và cùng cổng kiểm định. Chạy PDF thô tạo bản xuất 9 trường dạng nháp; `publication_ready` chỉ có thể bật sau khi candidate đã được đóng băng, kiểm tra đạt và nguồn được duyệt.

---

## 1. Cấu trúc dữ liệu đầu ra chuẩn 9 trường (`questions.json`)

Tệp `questions.json` là dữ liệu 9 trường của pipeline (`FINAL_KEYS`); xem `publication_ready` để biết dữ liệu đã qua duyệt nguồn hay còn là bản nháp:

| Trường | Kiểu dữ liệu | Mô tả chi tiết |
| :--- | :--- | :--- |
| `id` | `string` | Định danh từ SHA-256 nội dung PDF và vị trí câu hỏi (`doc_<sha256>_p1_q01`), không phụ thuộc tên file hoặc thư mục. |
| `type` | `string` | Loại câu hỏi: `multiple_choice` (Trắc nghiệm nhiều lựa chọn), `true_false` (Đúng/Sai), hoặc `short_answer` (Trả lời ngắn). |
| `question` | `string` | Nội dung câu hỏi/đề bài hoàn chỉnh (giữ nguyên LaTeX, công thức toán và liên kết ảnh Markdown nếu có). |
| `options` | `array[string]` | Danh sách các phương án/mệnh đề: dạng `["A. ...", "B. ...", "C. ...", "D. ..."]` cho trắc nghiệm; `["a) ...", "b) ...", "c) ...", "d) ..."]` cho đúng/sai; hoặc `[]` cho câu trả lời ngắn. |
| `answer` | `string` \| `object` | Đáp án chính thức: ký tự `A`/`B`/`C`/`D` cho trắc nghiệm; object `{ "a": "Đúng", "b": "Sai", ... }` cho đúng/sai; chuỗi giá trị số cho câu trả lời ngắn. |
| `solution` | `string` | Lời giải chi tiết đi kèm đề bài; chuỗi rỗng `""` khi nguồn không có lời giải. |
| `topic` | `string` | Chuyên đề toán học theo chuẩn chương trình GDPT 2018 (ví dụ: *Phương pháp tọa độ trong không gian*, *Nguyên hàm và tích phân*, *Vecto trong không gian*,...). |
| `cognitive_level` | `string` | Mức độ nhận thức chuẩn 4 bậc sư phạm: `nhận biết`, `thông hiểu`, `vận dụng`, hoặc `vận dụng cao`. |
| `images` | `array[string]` | Danh sách đường dẫn tương đối tới các tệp ảnh đính kèm trong thư mục `images/` phục vụ câu hỏi. |

---

## 2. Kiến trúc & luồng dữ liệu 2 stage

```
                ┌─────────────────────────────────────────────────────────────┐
                │                     PDF Đề Thi Toán Gốc                     │
                └──────────────────────────────┬──────────────────────────────┘
                                               │
                                               ▼
     ┌─────────────────────────────────────────────────────────────────────────────────┐
     │ STAGE 1: MinerU OCR & Phân Tách Cấu Trúc Đề (extraction.py, chunker.py)         │
     │ - Trích xuất text, công thức LaTeX, bounding box, block/span và hình ảnh        │
     │ - Nhận diện phần, loại câu và số câu theo tiêu đề thực tế của PDF              │
     │ - Ghép nối lời giải & truy xuất đáp án có chứng cứ (answer_resolver.py)        │
     │ - Khôi phục phương án bị lỗi qua ảnh crop PDF (pdf_option_recovery.py)          │
     └─────────────────────────────────────────┬───────────────────────────────────────┘
                                               │
                                               ▼
     ┌─────────────────────────────────────────────────────────────────────────────────┐
     │ STAGE 2: Qwen 3.5 4B Hiệu Đính & Phân Loại Toán (qwen_corrector.py)             │
     │ - Hiệu đính bám sát nguồn (Source Fidelity): so sánh đối chiếu text layer PDF   │
     │ - Sửa dính chữ, lỗi dấu, sai từ chuyên môn mà không làm thay đổi ngữ nghĩa toán │
     │ - Phân loại độ khó (Bloom) & Chuyên đề (Topic) theo schema rút gọn độc lập     │
     │ - Tự phục hồi (Resilience Fallback): tự chia nhỏ chunk lời giải nếu quá tải     │
     └─────────────────────────────────────────┬───────────────────────────────────────┘
                                               │
                                               ▼
     ┌─────────────────────────────────────────────────────────────────────────────────┐
     │ CỔNG KIỂM ĐỊNH & XUẤT BẢN TỰ ĐỘNG (artifact_consistency.py, run_pipeline.py)   │
     │ - Kiểm tra tính toàn vẹn 9 trường dữ liệu của questions.json                   │
     │ - Ghi SHA-256 cho PDF và các artifact liệt kê trong manifest.json              │
     │ - Tự động ghi: questions.json, candidate_questions.json, audit.json, quality.json│
     └─────────────────────────────────────────────────────────────────────────────────┘
```

### Chi tiết từng giai đoạn:

1. **Stage 1 (MinerU & Chunker):**
   - Đọc PDF bằng backend mặc định của MinerU, xuất `source.md`, `blocks.json`, `spans.json`, thư mục ảnh `images/` và `extraction_audit.json`.
   - `chunker.py` nhận diện cấu trúc phần và khoảng số câu từ chính PDF, rồi trích xuất phương án, mệnh đề và lời giải.
   - `answer_resolver.py` và `content_evidence.py` truy vết đáp án từ lời giải hoặc bảng đáp án. Khi không có lời giải, chỉ dùng đáp án bảng nếu xác định được duy nhất; bảng nhiều mã đề phải khớp mã đề in trên đề. Không tìm được đáp án thì để trống và yêu cầu rà soát.
   - Phụ lục chỉ có bảng đáp án được tách khỏi luồng câu hỏi; nhãn `Câu` trong bảng không tạo câu hỏi giả. Đề không có lời giải giữ `solution: ""`.
   - `pdf_option_recovery.py`: Với các câu trắc nghiệm bị lỗi OCR nhãn phương án, pipeline tự động cắt crop trực tiếp vùng phương án từ PDF khi tọa độ lưới hàng/cột hợp lệ.
   - Nếu MinerU bỏ sót trang có text layer đủ nội dung, Stage 1 giữ văn bản gốc của đúng trang làm bản phục hồi, ghi `pdf_text_fallback` và yêu cầu rà soát nguồn. Trang chỉ có ảnh vẫn chặn run khi MinerU bỏ sót. Câu dư chỉ xuất hiện trong phần lời giải được giữ làm cảnh báo, không làm mất candidate của các câu đề đã nhận diện.

2. **Stage 2 (Qwen 3.5 4B):**
   - Sử dụng `qwen3.5:4b` trên Ollama để hiệu đính **chỉ văn bản** và JSON đã trích xuất. Stage 2 không gửi ảnh cho Qwen; ảnh trong đề được MinerU trích xuất và lưu như artifact.
   - **Source Fidelity (`source_fidelity.py`):** Đối chiếu với lớp text layer nguyên bản của file PDF. Chỉ chấp nhận các chỉnh sửa từ ngữ của Qwen khi được lớp text PDF xác thực lân cận; tuyệt đối không cho phép mô hình tự ý đảo nghĩa mệnh đề (đúng/sai, lớn/nhỏ) hoặc tự sinh nội dung mới.
   - **Phân loại nhận thức toán học riêng biệt:** Một lượt gọi riêng chỉ phục vụ phân loại `topic` và `required_skill` (ánh xạ trực tiếp sang 4 mức Bloom: *Nhận biết*, *Thông hiểu*, *Vận dụng*, *Vận dụng cao*), không yêu cầu sinh trường lý do thừa nhằm tăng tốc độ suy luận.
   - **Cơ chế chia nhỏ chunk:** Khi lời giải vượt context hoặc request bị cắt, pipeline tách yêu cầu sửa câu hỏi khỏi các `solution_chunk` độc lập. Với đề không có lời giải, request bị cắt được thử lại bằng schema chỉ gồm câu hỏi và phương án/mệnh đề; `solution` vẫn là chuỗi rỗng. Ngân sách đầu ra của request câu hỏi được tính từ chính các trường này. Chunk lỗi schema hoặc phân vùng bị hỏng làm run dừng; nghi vấn thiếu nội dung được ghi vào `review_issues` để rà soát.

3. **Kiểm tra chất lượng & Xuất bản tự động (Gate & Serialization):**
   - Lượt chạy PDF thô tạo candidate và xuất bản nháp 9 trường. Việc công nhận dữ liệu đã duyệt cần nạp lại candidate đã đóng băng cùng gói phê duyệt gắn với SHA-256 nguồn; pipeline không tự gán trạng thái duyệt nguồn.
   - `run_pipeline.py` tự động ánh xạ toàn bộ các câu hỏi trích xuất thành công sang 9 trường chuẩn qua hàm `serialize_final`.
   - `artifact_consistency.py` kiểm định độ khớp số lượng câu, khớp 9 trường, khớp giữa `candidate_questions.json` và `questions.json`, tính toàn vẹn của ảnh và mã băm SHA-256 trước khi đóng `manifest.json`.

---

## 3. Danh mục Artifacts của một lượt chạy

Mỗi lượt chạy tạo một thư mục độc lập trong `output/` với các tệp dữ liệu sau:

| Tệp tin | Vai trò và nội dung |
| :--- | :--- |
| **`questions.json`** | Tệp 9 trường chuẩn (`FINAL_KEYS`) sau run thành công; có thể là bản nháp nếu `publication_ready=false`. Rỗng khi run lỗi. |
| `candidate_questions.json` | Tệp dữ liệu trung gian chi tiết: lưu toàn bộ snapshot của 2 stage, các lượt diff từ ngữ và danh sách cảnh báo `review_issues` để truy vết khi cần. |
| `manifest.json` | Bảng niêm phong: chứa SHA-256 của PDF nguồn và các artifact được liệt kê trong `artifact_sha256`. `profile.json` là file đo đạc tùy chọn, không nằm trong danh sách này. |
| `quality.json` | Thống kê số lượng câu hỏi theo loại, danh sách cảnh báo và trạng thái cổng phát hành (`publication_ready: true`). |
| `audit.json` | Nhật ký kiểm tra chi tiết theo từng câu: trạng thái Qwen, diff trước–sau, kiểm tra bất biến toán học và cảnh báo LaTeX. |
| `provenance.jsonl` | Dữ liệu truy vết nguồn gốc theo từng câu: số trang PDF, mã block, span tọa độ và bằng chứng quyết định đáp án. |
| `profile.json` | Nhật ký đo đạc hiệu năng (khi bật `--profile`): thời gian thực thi từng stage, số lượng request Ollama, prompt tokens, eval tokens và thông số thiết bị phần cứng. |
| `source.md`, `blocks.json`, `spans.json`, `rawimg/` | Sản phẩm trích xuất thô và toàn bộ ảnh nguồn MinerU, kể cả ảnh không thuộc câu hỏi. |
| `images/` | Chứa hình được dùng trong đề, phương án, mệnh đề hoặc lời giải của câu; ảnh trùng nội dung chỉ lưu một lần và đường dẫn tương ứng nằm trong field `images`. Ảnh crop hỗ trợ đọc phương án nằm trong `rawimg/`. |

---

## 4. Hướng dẫn thực thi (CLI Usage)

### Lệnh chạy toàn trình cơ bản:

Từ thư mục gốc dự án, với Python 3.10+:

```powershell
python -B -m Extraction_pipeline.run_pipeline "Data/DeThi/DeToan.pdf" `
  --output "output/Run_Moi" `
  --mode ocr `
  --qwen-model "qwen3.5:4b" `
  --qwen-endpoint "http://127.0.0.1:11434" `
  --llm-concurrency 1 `
  --profile
```

### Chạy hàng loạt cả cây `Data`:

```powershell
python -B -m Extraction_pipeline.run_pipeline "Data" `
  --output "output/batch" `
  --mode ocr `
  --model "qwen3.5:4b" `
  --llm-concurrency 1 `
  --profile
```

Lệnh tìm PDF đệ quy trong `NoSolutionTest/2025`, `NoSolutionTest/2026`, `SolutionTest/2025`, `SolutionTest/2026` và các thư mục con khác nếu có. Trên Kaggle, dùng đường dẫn thật của `Data` bên dưới `/kaggle/input/<tên-dataset>/.../Data`; notebook `qwen3-5-4b.ipynb` tự tìm cây chứa cả `NoSolutionTest` và `SolutionTest` khi Kaggle thêm thư mục cha.

Mỗi PDF có thư mục output riêng, giữ cây con tương ứng, ví dụ `output/batch/NoSolutionTest/2025/<tên-pdf>-<hash>/`. Nếu một PDF lỗi, pipeline ghi `run_failure.json` và `questions.json=[]` trong thư mục của file đó, cập nhật `output/batch/batch_summary.json`, rồi chạy PDF kế tiếp. Báo cáo được ghi lại sau từng file, gồm đường dẫn nguồn, output, trạng thái và lỗi. Mã thoát của cả batch là `1` nếu có ít nhất một file lỗi, nhưng lỗi không làm dừng các file còn lại.

Chạy lại cùng lệnh và cùng thư mục output để tiếp tục: PDF đã hoàn tất được bỏ qua; PDF lỗi hoặc dở dang được thử lại trong thư mục `-attempt-2`, `-attempt-3`, ... mà không ghi đè artifact cũ. Bản PDF thô thành công vẫn là bản nháp cho đến khi qua cổng duyệt nguồn.

Trong notebook Kaggle, sau khi batch kết thúc, cell cuối tạo `batch-artifacts.zip` chứa toàn bộ thư mục output: kết quả từng PDF (kể cả artifact lỗi), `batch_summary.json` và `batch_failures.json`. Notebook hiển thị một link để tải tất cả trong một lần.

### Giải thích các tham số CLI:

- `--output`: Thư mục lưu kết quả. Với một PDF, dùng thư mục mới; với batch, có thể dùng lại cùng thư mục để tiếp tục.
- `--mode`: Phương thức đọc của MinerU: `ocr` (mặc định), `auto` hoặc `txt`.
- `--mineru-tier`: Mức chất lượng MinerU: `basic` (mặc định cho OCR), `standard` hoặc `flash`.
- `--qwen-model`: Tên mô hình Qwen trên Ollama (mặc định: `qwen3.5:4b`).
- `--qwen-endpoint`: Địa chỉ API của Ollama (mặc định: `http://127.0.0.1:11434`).
- `--llm-concurrency`: Số lượng worker gọi song song tới Ollama (mặc định: `1` để đảm bảo ổn định VRAM trên GPU phổ thông).
- `--profile`: Kích hoạt đo đạc chi tiết thời gian và token, xuất tệp `profile.json`.
- `--strict`: Trả mã lỗi khác 0 nếu cổng chất lượng phát hiện sự cố không hợp lệ.
- `--candidate-file`: Dùng khi muốn nạp lại một tệp candidate có sẵn để kiểm tra/xuất bản mà không cần chạy lại PDF từ đầu.

### Lệnh kiểm tra tính nhất quán dữ liệu:

Kiểm tra mã băm SHA-256, liên kết ảnh và tính toàn vẹn 9 trường của một run:

```powershell
python -B -m Extraction_pipeline.artifact_consistency "output/Run_Moi"
```

### Kiểm kê cấu trúc toàn bộ PDF:

```powershell
python -B -m Extraction_pipeline.audit_corpus Data --output output/corpus_audit.json
```

Báo cáo kiểm tra từng PDF bằng text layer, không chạy MinerU hay mô hình. Kết quả 270/288 trong `CORPUS_GENERALIZATION_REPORT.md` là số đo của một lần kiểm kê trước đây; thư mục `Data` hiện có 764 PDF nên phải chạy lại lệnh trên để có số liệu cho tập hiện tại. Không được tự suy diễn câu hỏi từ phần lời giải. Khoảng số câu ghi trong tiêu đề được dùng để phát hiện câu thiếu, kể cả câu cuối phần.

### Lệnh chạy kiểm thử tự động:

Chạy các bài test tự động của pipeline bằng `pytest`:

```powershell
python -B -m pytest -q Extraction_pipeline
```

---

## 5. Cấu trúc mô-đun mã nguồn trong `Extraction_pipeline/`

Các mô-đun chính của pipeline:

```
Extraction_pipeline/
├── run_pipeline.py                 # Điều phối trung tâm, CLI, kiểm tra gate và xuất questions.json
├── extraction.py                   # Giao tiếp MinerU OCR, tạo IR và kiểm tra tính toàn vẹn trang
├── chunker.py                      # Phân tích cú pháp đề thi, chia 3 phần, trích xuất phương án & lời giải
├── answer_resolver.py              # Bóc tách và xác thực đáp án có chứng cứ từ lời giải / bảng đáp án
├── text_protection.py              # Bảo vệ công thức, số và asset khi hiệu đính văn bản
├── qwen_corrector.py               # Stage 2: Hiệu đính Qwen, schema phân loại Bloom/Topic, fallback chunking
├── source_fidelity.py              # Đối chiếu độ tin cậy với lớp text layer gốc của file PDF
├── pdf_option_recovery.py          # Tự động cắt crop ảnh phương án từ PDF khi OCR bị mất/lỗi nhãn
├── content_evidence.py             # Quản lý bằng chứng nội dung và tọa độ hình học
├── latex_sanitizer.py              # Kiểm tra cú pháp biểu thức LaTeX toán học
├── math_structure.py               # Kiểm tra tính bất biến của cấu trúc toán và biến số
├── math_fragmentation_metric.py    # Đo lường mức độ phân mảnh công thức toán
├── artifact_consistency.py         # Cổng kiểm định tính nhất quán và bảo chứng mã băm SHA-256
├── pipeline_profiler.py            # Công cụ đo đạc thời gian, bộ nhớ và token Ollama
├── check_fidelity_replay.py        # Tiện ích kiểm tra nhanh replay sửa chữ không cần gọi MinerU
├── check_bloom_runtime.py          # Tiện ích kiểm tra dự đoán Bloom độc lập
├── style/                          # Bộ hồ sơ phong cách chuẩn và ví dụ mẫu toán học
├── vendor/katex/                   # Thư viện KaTeX hỗ trợ phân tích cú pháp biểu thức
├── audit_corpus.py                 # Kiểm kê cấu trúc PDF trên toàn bộ corpus
└── test_*.py                       # Kiểm thử parser, bằng chứng và cổng xuất bản
```

---

## 6. Môi trường và Yêu cầu hệ thống

1. **Python:** Phiên bản 3.10 trở lên.
2. **Thư viện Python:** Cài đặt các phụ thuộc từ `Extraction_pipeline/requirements.txt`; cài MinerU trong môi trường hỗ trợ riêng và `pytest` để chạy kiểm thử.
3. **Ollama Service:**
   - Dịch vụ Ollama phải đang hoạt động tại cổng `11434`.
   - Tải model trước khi chạy: `ollama pull qwen3.5:4b`.
   - Mô hình Qwen bắt buộc phải chạy trên GPU VRAM (tối thiểu 4GB VRAM). Khuyến nghị giải phóng VRAM trước khi chạy để tránh tràn bộ nhớ sang RAM hệ thống.
   - Lập kế hoạch context cần `tokenizer.json` của `Qwen/Qwen3.5-4B` và thư viện `tokenizers`; đặt `QWEN_TOKENIZER_PATH` đến file này. Notebook Kaggle tải tokenizer và thiết lập biến môi trường tự động.
