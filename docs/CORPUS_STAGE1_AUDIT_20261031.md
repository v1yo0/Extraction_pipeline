# Kiểm tra cấu trúc 288 PDF — 31/10/2026

Phạm vi: đọc lớp văn bản của từng trang PDF bằng PyMuPDF và chạy parser Stage 1. Đây không phải kết quả MinerU trên toàn bộ corpus, và chưa kiểm chứng ViT5/Qwen.

- PDF: 288; trang: 4.784.
- Qua gate Stage 1 trên lớp văn bản PDF: 249.
- Cần kiểm tra thêm: 39.
- Nhận diện đúng 22 câu: 278.

## Nhóm lỗi còn lại

- `orphan_solution`: 32 PDF (một PDF có thể thuộc nhiều nhóm).
- `question_coverage`: 10 PDF (một PDF có thể thuộc nhiều nhóm).
- `question_number_gaps`: 2 PDF (một PDF có thể thuộc nhiều nhóm).
- `missing_solution_section`: 2 PDF (một PDF có thể thuộc nhiều nhóm).
- `part_heading_without_questions`: 1 PDF (một PDF có thể thuộc nhiều nhóm).

## Các PDF cần kiểm tra thêm

| PDF | Số câu | Nhóm lỗi |
|---|---:|---|
| `Data/2025/MockTestPaper2025/BacNinh/ĐỀ+GIẢI-CHI-TIẾT-DE-thi-thu-tn-2025-lan-1-mon-toan-truong-thpt-thuan-thanh-1-2-bac-ninh.pdf` | 21 | question_coverage, question_number_gaps |
| `Data/2025/MockTestPaper2025/BenTre/3. Đề thi thử tốt nghiệp THPT 2025 Toán học THPT Bến Tre - Vĩnh Phúc - có lời giải-1735393310.pdf` | 21 | question_coverage |
| `Data/2025/MockTestPaper2025/HaTinh/de-thi-thu-tn-thpt-2025-so-gd-dt-ha-tinh.pdf` | 22 | orphan_solution |
| `Data/2025/MockTestPaper2025/NamDinh/DE-VA-HD-GIAI-de-thi-thu-tn-thpt-2025-lan-1-mon-toan-truong-thpt-truc-ninh-nam-dinh.pdf` | 21 | orphan_solution, question_coverage |
| `Data/2025/MockTestPaper2025/NinhBinh/de-toan-ninh-binh.pdf` | 22 | orphan_solution |
| `Data/2025/MockTestPaper2025/No-Province/Ngọc-Huyền-LB-12-đề-chuẩn-cấu-trúc__de_02.pdf` | 22 | orphan_solution |
| `Data/2025/MockTestPaper2025/No-Province/Ngọc-Huyền-LB-12-đề-chuẩn-cấu-trúc__de_10.pdf` | 22 | orphan_solution |
| `Data/2025/MockTestPaper2025/No-Province/thuvienhoclieu.com-20-De-on-thi-TN-THPT-2025-giai-chi-tiet__de_01.pdf` | 22 | orphan_solution |
| `Data/2025/MockTestPaper2025/No-Province/thuvienhoclieu.com-20-De-on-thi-TN-THPT-2025-giai-chi-tiet__de_02.pdf` | 22 | orphan_solution |
| `Data/2025/MockTestPaper2025/No-Province/thuvienhoclieu.com-20-De-on-thi-TN-THPT-2025-giai-chi-tiet__de_03.pdf` | 21 | orphan_solution, question_coverage |
| `Data/2025/MockTestPaper2025/No-Province/thuvienhoclieu.com-20-De-on-thi-TN-THPT-2025-giai-chi-tiet__de_06.pdf` | 22 | orphan_solution |
| `Data/2025/MockTestPaper2025/No-Province/thuvienhoclieu.com-20-De-on-thi-TN-THPT-2025-giai-chi-tiet__de_09.pdf` | 22 | orphan_solution |
| `Data/2025/MockTestPaper2025/No-Province/thuvienhoclieu.com-20-De-on-thi-TN-THPT-2025-giai-chi-tiet__de_12.pdf` | 22 | orphan_solution |
| `Data/2025/MockTestPaper2025/No-Province/thuvienhoclieu.com-20-De-on-thi-TN-THPT-2025-giai-chi-tiet__de_14.pdf` | 22 | orphan_solution |
| `Data/2025/MockTestPaper2025/No-Province/thuvienhoclieu.com-20-De-on-thi-TN-THPT-2025-giai-chi-tiet__de_18.pdf` | 22 | orphan_solution |
| `Data/2025/MockTestPaper2025/No-Province/thuvienhoclieu.com-20-De-on-thi-TN-THPT-2025-giai-chi-tiet__de_19.pdf` | 22 | orphan_solution |
| `Data/2025/MockTestPaper2025/No-Province/thuvienhoclieu.com-20-De-on-thi-TN-THPT-2025-giai-chi-tiet__de_20.pdf` | 22 | orphan_solution |
| `Data/2025/MockTestPaper2025/No-Province/thuvienhoclieu.com-20-De-toan-on-thi-TN-THPT-2025__de_01.pdf` | 22 | orphan_solution |
| `Data/2025/MockTestPaper2025/No-Province/thuvienhoclieu.com-20-De-toan-on-thi-TN-THPT-2025__de_06.pdf` | 22 | orphan_solution |
| `Data/2025/MockTestPaper2025/No-Province/thuvienhoclieu.com-20-De-toan-on-thi-TN-THPT-2025__de_13.pdf` | 22 | orphan_solution |
| `Data/2025/MockTestPaper2025/No-Province/thuvienhoclieu.com-20-De-toan-on-thi-TN-THPT-2025__de_14.pdf` | 22 | orphan_solution |
| `Data/2025/MockTestPaper2025/No-Province/thuvienhoclieu.com-20-De-toan-on-thi-TN-THPT-2025__de_15.pdf` | 22 | orphan_solution |
| `Data/2025/MockTestPaper2025/No-Province/thuvienhoclieu.com-20-De-toan-on-thi-TN-THPT-2025__de_18.pdf` | 22 | orphan_solution |
| `Data/2025/MockTestPaper2025/No-Province/thuvienhoclieu.com-20-De-toan-on-thi-TN-THPT-2025__de_19.pdf` | 22 | orphan_solution |
| `Data/2025/MockTestPaper2025/No-Province/thuvienhoclieu.com-Bo-10-De-on-thi-TN-THPT-2025-Bam-sat-minh-hoa__de_03.pdf` | 22 | orphan_solution |
| `Data/2025/MockTestPaper2025/PhuTho/thuvienhoclieu.com-De-thi-thu-tot-nghiep-2025-mon-Toan-So-GD-Phu-Tho-Lan-2.pdf` | 19 | question_coverage |
| `Data/2025/MockTestPaper2025/ThanhHoa/de-khao-sat-lan-1-toan-12-nam-2024-2025-truong-thpt-thach-thanh-1-thanh-hoa.pdf` | 22 | missing_solution_section |
| `Data/2025/MockTestPaper2025/ThanhHoa/thuvienhoclieu.com-De-thi-thu-tot-nghiep-2025-mon-Toan-So-GD-Thanh-Hoa-Lan-2.pdf` | 21 | orphan_solution, question_coverage |
| `Data/2025/MockTestPaper2025/TP.HCM/de-thi-thu-toan-tn-thpt-2025-truong-nguyen-khuyen-le-thanh-tong-tp-hcm.pdf` | 22 | orphan_solution |
| `Data/2025/MockTestPaper2025/VinhPhuc/Bộ-30-đề-minh-họa-THPT-Quốc-Gia-từ-30-trường-THPT-VP__de_02_BenTre.pdf` | 21 | question_coverage |
| `Data/2025/MockTestPaper2025/VinhPhuc/Bộ-30-đề-minh-họa-THPT-Quốc-Gia-từ-30-trường-THPT-VP__de_13_NgoGiaTu.pdf` | 22 | orphan_solution |
| `Data/2025/MockTestPaper2025/VinhPhuc/Bộ-30-đề-minh-họa-THPT-Quốc-Gia-từ-30-trường-THPT-VP__de_16_NguyenThiGiang.pdf` | 22 | missing_solution_section |
| `Data/2025/MockTestPaper2025/VinhPhuc/loi-giai-chi-tiet-de-thi-thu-tot-nghiep-thpt-2025-mon-toan-cua-cac-so-gddt__de_02.pdf` | 12 | orphan_solution, part_heading_without_questions, question_coverage |
| `Data/2026/MockTestPaper2026/DaNang/thuvienhoclieu.com-De-tham-khao-Tot-Nghiep-2026-Toan-THPT-Kham-Duc-Da-Nang.pdf` | 22 | orphan_solution |
| `Data/2026/MockTestPaper2026/No-Province/40-de-on-thi-tot-nghiep-thpt-2026-mon-toan-co-loi-giai-chi-tiet-truong-ngoc-vy__de_25.pdf` | 22 | orphan_solution |
| `Data/2026/MockTestPaper2026/No-Province/40-de-on-thi-tot-nghiep-thpt-2026-mon-toan-co-loi-giai-chi-tiet-truong-ngoc-vy__de_26.pdf` | 21 | orphan_solution, question_coverage |
| `Data/2026/MockTestPaper2026/No-Province/thuvienhoclieu.com-Bo-10-de-thi-thu-TN-THPT-2026-mon-Toan__de_08.pdf` | 22 | orphan_solution |
| `Data/2026/MockTestPaper2026/ThanhHoa/De-thi-thu-tot-nghiep-THPT-2026-mon-Toan-Thanh-Hoa.pdf` | 20 | question_coverage, question_number_gaps |
| `Data/2026/MockTestPaper2026/TP.HCM/thuvienhoclieu.com-Bo-10-de-on-tot-2026-Cum-truong-TP-HCM__de_04.pdf` | 22 | orphan_solution |

## Hai PDF trong ảnh lỗi

- Bắc Giang 2025: MinerU 22 câu (12–4–6), không còn lỗi cấu trúc chặn.
- BR-VT 2025: MinerU 22 câu (12–4–6), không còn lỗi cấu trúc chặn.
- Hai file này chưa được chạy lại ViT5 và Qwen trong lượt kiểm tra này.
