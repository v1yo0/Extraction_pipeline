# Pipeline trích xuất đề Toán (VNHSGE Standard)

## Mục tiêu và nguyên tắc

- Đọc PDF trong toàn bộ Data (288 file PDF digital chuẩn GDPT 2018), không ràng buộc tên file, số câu hay ma trận cố định.
- Bảo toàn đề, phương án, lời giải; không tự giải bài, thêm nghiệm hoặc đổi dấu để làm đẹp kết quả.
- Theo cách biểu diễn văn bản + LaTeX + hình rời ở mục 5.1–5.1.2 VNHSGE: https://arxiv.org/pdf/2305.12199.
- Dùng `$...$` cho công thức trong JSON. Tự động bọc delimiter cho các ký hiệu toán trần (`\Delta`, `\perp`, `\parallel`, `\in`, `\Rightarrow`).
- **Chính sách đáp án (Solution-First):** Ưu tiên tuyệt đối lời giải chi tiết; bảng đáp án chỉ dùng làm fallback khi lời giải khuyết. Bất đồng giữa bảng và lời giải được lưu vết vào `provenance`, không gán `null`.
- **Kiến trúc tinh gọn không VLM:** Sử dụng MinerU cho Layout/OCR, kết hợp lớp chữ native PDF và mô hình ngôn ngữ text-only Qwen2.5 7B Q4 qua Ollama để gán nhãn metadata (topic/bloom).

## Chạy

Chạy từ thư mục KLTN bằng Python 3.10 trở lên. Cài `requirements.txt` vào môi trường Python của bạn.

```powershell
$env:MINERU_EXE = 'đường-dẫn-tới-mineru.exe'
$env:NODE_EXE = 'đường-dẫn-tới-node.exe'
python -B -m pipeline.run_pipeline 'Data/đường-dẫn-đề.pdf' --output output --model qwen2.5:7b
```

### Các tùy chọn CLI chính:
- `--mode ocr` mặc định; `--mode auto` để MinerU tự chọn; `--mode txt` khi lớp chữ PDF phù hợp.
- `--model qwen2.5:7b`: mô hình phân loại metadata (topic/bloom), không can thiệp viết lại đề hay lời giải.
- `--no-llm`: không phân loại bằng LLM, giữ nhãn có sẵn từ rule/source và để null nếu thiếu.
- `--strict`: trả mã thoát khác 0 khi còn vấn đề cần duyệt. Không dùng mã thoát 0 như chứng nhận 10/10.
- `--extraction-dir`: tái sử dụng kết quả MinerU đã trích xuất từ trước (khớp SHA-256 PDF nguồn).
- `--overwrite`: cho phép ghi đè thư mục output khi chạy lại kiểm nghiệm.

Xử lý toàn bộ dữ liệu khi cần:

```powershell
python -B -m pipeline.run_pipeline Data --output output --model qwen2.5:7b --strict
```

## Cấu trúc đầu ra của một đề

- `manifest.json`: phiên bản pipeline, hash PDF nguồn, cấu hình model, policy đáp án và dấu thời gian.
- `questions.json`: nội dung 22 câu có cấu trúc, nhãn và provenance.
- `quality.json`: số lỗi, kiểm tra cấu trúc, kết quả biên dịch KaTeX và cổng kiểm soát chất lượng.
- `source.md`: bản văn bản sau ghép nguồn, dùng truy vết và đối chiếu.
- `extraction_audit.json`: nhật ký các thay đổi và làm sạch giữa các bước.
- `review_preview.html`: trang đối chiếu nhanh với mã LaTeX và hình ảnh.
- `review.html`: trang đối chiếu ngoại tuyến với công thức KaTeX render chuẩn.
- `images/`: hình ảnh đề bài và lời giải được trích xuất.

## Kiểm thử hồi quy

```powershell
python -B -m unittest pipeline.test_pipeline -v
```
