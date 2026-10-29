# Pipeline trích xuất đề thi Toán THPT (Automated 3-Stage Extraction Pipeline)

Pipeline xử lý tự động đề thi Toán THPT Quốc gia từ tệp PDF thô sang định dạng dữ liệu chuẩn JSON 9 trường theo quy trình 3 giai đoạn: **MinerU OCR → ViT5 Tiếng Việt → Qwen 2.5 3B Hiệu đính & Phân loại → Cổng kiểm định & Tự động xuất bản (`questions.json`)**.

Hệ thống hoạt động **hoàn toàn tự động (End-to-End)**: khi cả 3 giai đoạn hoàn tất thành công và vượt qua kiểm định cấu trúc, toàn bộ danh sách câu hỏi được serialize và xuất thẳng ra tệp kết quả cuối cùng [`questions.json`](file:///c:/Users/atmda/Downloads/KhoaLuan/output/E2E_QuangNgai_Run20_20261030/questions.json) mà không cần con người phê duyệt thủ công từng lượt chạy. Toàn bộ bằng chứng truy vết, snapshot và sai biệt (diff) của các giai đoạn vẫn được lưu trữ đầy đủ trong `candidate_questions.json` và `provenance.jsonl`.

---

## 1. Cấu trúc dữ liệu đầu ra chuẩn 9 trường (`questions.json`)

Tệp `questions.json` là sản phẩm chính thức của pipeline, tuân thủ nghiêm ngặt hợp đồng 9 trường dữ liệu cốt lõi (`FINAL_KEYS`):

| Trường | Kiểu dữ liệu | Mô tả chi tiết |
| :--- | :--- | :--- |
| `id` | `string` | Định danh toàn cục duy nhất cho từng câu hỏi (ví dụ: `2026_quangngai_de_thi_thu_tn_thpt_2_1de8e9_p1_q01`). |
| `type` | `string` | Loại câu hỏi: `multiple_choice` (Trắc nghiệm nhiều lựa chọn), `true_false` (Đúng/Sai), hoặc `short_answer` (Trả lời ngắn). |
| `question` | `string` | Nội dung câu hỏi/đề bài hoàn chỉnh (giữ nguyên LaTeX, công thức toán và liên kết ảnh Markdown nếu có). |
| `options` | `array[string]` | Danh sách các phương án/mệnh đề: dạng `["A. ...", "B. ...", "C. ...", "D. ..."]` cho trắc nghiệm; `["a) ...", "b) ...", "c) ...", "d) ..."]` cho đúng/sai; hoặc `[]` cho câu trả lời ngắn. |
| `answer` | `string` \| `object` | Đáp án chính thức: ký tự `A`/`B`/`C`/`D` cho trắc nghiệm; object `{ "a": "Đúng", "b": "Sai", ... }` cho đúng/sai; chuỗi giá trị số cho câu trả lời ngắn. |
| `solution` | `string` | Lời giải chi tiết hoàn chỉnh đi kèm đề bài. |
| `topic` | `string` | Chuyên đề toán học theo chuẩn chương trình GDPT 2018 (ví dụ: *Phương pháp tọa độ trong không gian*, *Nguyên hàm và tích phân*, *Vecto trong không gian*,...). |
| `cognitive_level` | `string` | Mức độ nhận thức chuẩn 4 bậc sư phạm: `nhận biết`, `thông hiểu`, `vận dụng`, hoặc `vận dụng cao`. |
| `images` | `array[string]` | Danh sách đường dẫn tương đối tới các tệp ảnh đính kèm trong thư mục `images/` phục vụ câu hỏi. |

---

## 2. Kiến trúc & Luồng dữ liệu 3 giai đoạn

```
                ┌─────────────────────────────────────────────────────────────┐
                │                     PDF Đề Thi Toán Gốc                     │
                └──────────────────────────────┬──────────────────────────────┘
                                               │
                                               ▼
     ┌─────────────────────────────────────────────────────────────────────────────────┐
     │ STAGE 1: MinerU OCR & Phân Tách Cấu Trúc Đề (extraction.py, chunker.py)         │
     │ - Trích xuất text, công thức LaTeX, bounding box, block/span và hình ảnh        │
     │ - Tách 3 phần: Phần I (12 câu TN), Phần II (4 câu Đ/S), Phần III (6 câu TLN)   │
     │ - Ghép nối lời giải & truy xuất đáp án có chứng cứ (answer_resolver.py)        │
     │ - Khôi phục phương án bị lỗi qua ảnh crop PDF (pdf_option_recovery.py)          │
     └─────────────────────────────────────────┬───────────────────────────────────────┘
                                               │
                                               ▼
     ┌─────────────────────────────────────────────────────────────────────────────────┐
     │ STAGE 2: ViT5 Phục Hồi Dấu & Sửa Chính Tả (vietnamese_corrector.py)             │
     │ - Mask toàn bộ công thức toán, số, biến số bằng placeholder an toàn            │
     │ - Chạy mô hình ViT5 (bmd1905/vietnamese-correction-v2) theo batch              │
     │ - Bảo đảm bất biến: kiểm tra khôi phục đầy đủ 100% placeholder trước khi nhận   │
     │ - Giải phóng mô hình khỏi bộ nhớ trước khi chuyển sang Stage 3                 │
     └─────────────────────────────────────────┬───────────────────────────────────────┘
                                               │
                                               ▼
     ┌─────────────────────────────────────────────────────────────────────────────────┐
     │ STAGE 3: Qwen 2.5 3B Hiệu Đính & Phân Loại Toán (qwen_corrector.py)             │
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
     │ - Niêm phong mã băm SHA-256 cho toàn bộ artifacts vào manifest.json            │
     │ - Tự động ghi: questions.json, candidate_questions.json, audit.json, quality.json│
     └─────────────────────────────────────────────────────────────────────────────────┘
```

### Chi tiết từng giai đoạn:

1. **Stage 1 (MinerU & Chunker):**
   - Đọc PDF bằng backend mặc định của MinerU, xuất `source.md`, `blocks.json`, `spans.json`, thư mục ảnh `images/` và `extraction_audit.json`.
   - `chunker.py` phân tích cú pháp đề theo 3 phần chuẩn, nhận diện phương án A–D, mệnh đề a–d, trích xuất lời giải.
   - `answer_resolver.py` và `content_evidence.py` truy vết đáp án từ bảng đáp án hoặc câu kết luận lời giải có chứng cứ tọa độ.
   - `pdf_option_recovery.py`: Với các câu trắc nghiệm bị lỗi OCR nhãn phương án, pipeline tự động cắt crop trực tiếp vùng phương án từ PDF khi tọa độ lưới hàng/cột hợp lệ.

2. **Stage 2 (ViT5 Corrector):**
   - Dùng checkpoint `bmd1905/vietnamese-correction-v2` với cơ chế mask bảo vệ toán học nghiêm ngặt: toàn bộ công thức LaTeX, số liệu, đơn vị, bảng và nhãn được thay thế bằng token placeholder đặc biệt.
   - Xử lý văn bản theo batch (mặc định `--vi-batch-size 8`), chia nhỏ văn bản dài tại ranh giới an toàn.
   - Kiểm tra bất biến: nếu output ViT5 làm mất hoặc lệch thứ tự bất kỳ placeholder nào, hệ thống tự động fallback chạy riêng đoạn chữ giữa các placeholder.
   - Giải phóng hoàn toàn mô hình ViT5 khỏi bộ nhớ RAM/VRAM trước khi chuyển sang Stage 3.

3. **Stage 3 (Qwen 2.5 3B Instruct):**
   - Sử dụng mô hình `qwen2.5:3b-instruct-q5_K_M` chạy trên Ollama (bắt buộc dùng GPU VRAM).
   - **Source Fidelity (`source_fidelity.py`):** Đối chiếu với lớp text layer nguyên bản của file PDF. Chỉ chấp nhận các chỉnh sửa từ ngữ của Qwen khi được lớp text PDF xác thực lân cận; tuyệt đối không cho phép mô hình tự ý đảo nghĩa mệnh đề (đúng/sai, lớn/nhỏ) hoặc tự sinh nội dung mới.
   - **Phân loại nhận thức toán học riêng biệt:** Một lượt gọi riêng chỉ phục vụ phân loại `topic` và `required_skill` (ánh xạ trực tiếp sang 4 mức Bloom: *Nhận biết*, *Thông hiểu*, *Vận dụng*, *Vận dụng cao*), không yêu cầu sinh trường lý do thừa nhằm tăng tốc độ suy luận.
   - **Cơ chế Fallback chia nhỏ chunk:** Khi một câu hỏi có lời giải rất dài vượt quá context hoặc bị timeout/lỗi ở request monolithic, hệ thống tự động kích hoạt fallback chia lời giải thành các `solution_chunk` độc lập để xử lý trọn vẹn, không bao giờ để pipeline bị sập.

4. **Kiểm tra chất lượng & Xuất bản tự động (Gate & Serialization):**
   - Không còn yêu cầu bước duyệt thủ công qua cờ `--reviewed`.
   - `run_pipeline.py` tự động ánh xạ toàn bộ các câu hỏi trích xuất thành công sang 9 trường chuẩn qua hàm `serialize_final`.
   - `artifact_consistency.py` kiểm định độ khớp số lượng câu, khớp 9 trường, khớp giữa `candidate_questions.json` và `questions.json`, tính toàn vẹn của ảnh và mã băm SHA-256 trước khi đóng `manifest.json` với trạng thái `completed`.

---

## 3. Danh mục Artifacts của một lượt chạy

Mỗi lượt chạy tạo một thư mục độc lập trong `output/` với các tệp dữ liệu sau:

| Tệp tin | Vai trò và nội dung |
| :--- | :--- |
| **`questions.json`** | **Tệp dữ liệu chính thức hoàn chỉnh** gồm 22 câu hỏi theo đúng 9 trường chuẩn (`FINAL_KEYS`), sẵn sàng sử dụng ngay. |
| `candidate_questions.json` | Tệp dữ liệu trung gian chi tiết: lưu toàn bộ snapshot thô của 3 stage, các lượt diff từ ngữ và danh sách cảnh báo `review_issues` để truy vết khi cần. |
| `manifest.json` | Bảng niêm phong bảo chứng: chứa mã băm SHA-256 của file nguồn PDF và tất cả các tệp artifact sinh ra, đảm bảo tính toàn vẹn 100%. |
| `quality.json` | Thống kê số lượng câu hỏi theo loại, danh sách cảnh báo và trạng thái cổng phát hành (`publication_ready: true`). |
| `audit.json` | Nhật ký kiểm tra chi tiết theo từng câu: trạng thái ViT5/Qwen, diff trước–sau, kiểm tra bất biến toán học và cảnh báo LaTeX. |
| `provenance.jsonl` | Dữ liệu truy vết nguồn gốc theo từng câu: số trang PDF, mã block, span tọa độ và bằng chứng quyết định đáp án. |
| `profile.json` | Nhật ký đo đạc hiệu năng (khi bật `--profile`): thời gian thực thi từng stage, số lượng request Ollama, prompt tokens, eval tokens và thông số thiết bị phần cứng. |
| `source.md`, `blocks.json`, `spans.json`, `images/` | Toàn bộ sản phẩm trích xuất thô và thư mục chứa ảnh trích xuất từ MinerU. |

---

## 4. Hướng dẫn thực thi (CLI Usage)

### Lệnh chạy toàn trình cơ bản:

Từ thư mục gốc dự án, với Python 3.10+:

```powershell
python -B -m Extraction_pipeline.run_pipeline "Data/DeThi/DeToan.pdf" `
  --output "output/Run_Moi" `
  --mode ocr `
  --vi-model "bmd1905/vietnamese-correction-v2" `
  --vi-device auto `
  --vi-batch-size 8 `
  --qwen-model "qwen2.5:3b-instruct-q5_K_M" `
  --qwen-endpoint "http://127.0.0.1:11434" `
  --llm-concurrency 1 `
  --profile
```

### Giải thích các tham số CLI:

- `--output`: Thư mục lưu kết quả. Mỗi lượt chạy nên chỉ định một thư mục mới (không ghi đè).
- `--mode`: Phương thức đọc của MinerU: `ocr` (mặc định), `auto` hoặc `txt`.
- `--mineru-tier`: Mức chất lượng MinerU: `basic` (mặc định cho OCR), `standard` hoặc `flash`.
- `--vi-model`: Đường dẫn hoặc định danh Hugging Face của mô hình ViT5 sửa tiếng Việt.
- `--vi-device`: Thiết bị chạy ViT5: `auto` (ưu tiên CUDA nếu có, nếu không thì CPU), `cuda` hoặc `cpu`.
- `--vi-batch-size`: Kích thước batch cho ViT5 (mặc định: `8`).
- `--qwen-model`: Tên mô hình Qwen trên Ollama (chuẩn dự án: `qwen2.5:3b-instruct-q5_K_M`).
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

### Lệnh chạy kiểm thử tự động (11 Test Suites):

Chạy toàn bộ 133 bài test tự động của pipeline bằng `pytest`:

```powershell
python -B -m pytest -q Extraction_pipeline
```

---

## 5. Cấu trúc mô-đun mã nguồn trong `Extraction_pipeline/`

Toàn bộ mã nguồn của pipeline đã được tối ưu hóa, chuẩn hóa và dọn sạch các thành phần thừa:

```
Extraction_pipeline/
├── run_pipeline.py                 # Điều phối trung tâm, CLI, kiểm tra gate và xuất questions.json
├── extraction.py                   # Giao tiếp MinerU OCR, tạo IR và kiểm tra tính toàn vẹn trang
├── chunker.py                      # Phân tích cú pháp đề thi, chia 3 phần, trích xuất phương án & lời giải
├── answer_resolver.py              # Bóc tách và xác thực đáp án có chứng cứ từ lời giải / bảng đáp án
├── vietnamese_corrector.py         # Stage 2: Sửa lỗi tiếng Việt ViT5 kèm cơ chế mask toán học
├── qwen_corrector.py               # Stage 3: Hiệu đính Qwen, schema phân loại Bloom/Topic, fallback chunking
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
└── test_*.py                       # 11 tệp kiểm thử tự động (133 test cases PASS 100%)
```

---

## 6. Môi trường và Yêu cầu hệ thống

1. **Python:** Phiên bản 3.10 trở lên.
2. **Thư viện Python:** Cài đặt đầy đủ từ [`Extraction_pipeline/requirements.txt`](file:///c:/Users/atmda/Downloads/KhoaLuan/Extraction_pipeline/requirements.txt) (`torch`, `transformers`, `tokenizers`, `mineru`, `pdfplumber`, `pydantic`, `pytest`,...).
3. **Mô hình ViT5:** Checkpoint `bmd1905/vietnamese-correction-v2` tự động tải từ Hugging Face Cache.
4. **Ollama Service:**
   - Dịch vụ Ollama phải đang hoạt động tại cổng `11434`.
   - Đã tải sẵn model: `ollama pull qwen2.5:3b-instruct-q5_K_M`.
   - Mô hình Qwen bắt buộc phải chạy trên GPU VRAM (tối thiểu 4GB VRAM). Khuyến nghị giải phóng VRAM trước khi chạy để tránh tràn bộ nhớ sang RAM hệ thống.
