# Mã xây dựng dữ liệu, tinh chỉnh và đánh giá

Thư mục này chứa 10 tệp mã của phần huấn luyện và đánh giá. Mã trích xuất PDF đã có sẵn ở thư mục gốc của repository, với hướng dẫn trong [`../README.md`](../README.md); các tệp ở đây không thuộc pipeline trích xuất.

| Tệp | Vai trò |
| --- | --- |
| `build_eval_dataset.ipynb` | Chuẩn bị tập kiểm tra độc lập. |
| `build_sft_dataset.ipynb` | Xây dựng dữ liệu SFT và tập kiểm định. |
| `data_statistics.ipynb` | Thống kê bộ dữ liệu. |
| `eval_m0_qwen25_3b_baseline.ipynb` | Đánh giá mô hình nền M0. |
| `finetune_eval_e1_qwen25_3b_lora.ipynb` | Tinh chỉnh và đánh giá E1. |
| `finetune_eval_ablation_addsol_qwen25_3b_lora.ipynb` | Đối chứng AddSol-LF và AddSol-RF. |
| `finetune_eval_m1_qwen25_3b_lora.ipynb` | Tinh chỉnh và đánh giá M1. |
| `finetune_eval_m1_aug_qwen25_3b_lora.ipynb` | Tinh chỉnh và đánh giá M1-Aug. |
| `gradio_demo.py` | Giao diện thử nghiệm nạp đề, giải và chấm bằng cấu hình đã chọn. |
| `gradio_pipeline_test.ipynb` | Khởi chạy giao diện Gradio trên Colab. |

Đầu ra các lần chạy cũ đã được bỏ khỏi notebook khi đưa lên GitHub. Dữ liệu, checkpoint và trọng số mô hình cần được cung cấp riêng theo đường dẫn cấu hình trong notebook. Notebook demo hiện sử dụng bố cục Google Drive riêng của dự án, trong đó `gradio_demo.py` và thư mục `Extraction_pipeline` nằm cùng thư mục; cần giữ bố cục đó hoặc chỉnh đường dẫn trước khi chạy. Trong notebook demo, chọn **M0**, **M1** hoặc **M1-Aug**: M0 tải mô hình gốc `Qwen/Qwen2.5-3B-Instruct` theo ID, còn M1 và M1-Aug đọc thư mục `merged_model` tương ứng trên Drive.

Để nạp JSON/JSONL đã có, giữ `ENABLE_PDF_EXTRACTION = False`: notebook bỏ qua cài MinerU và khởi động Ollama/Qwen trích xuất. vLLM vẫn cần cho bước giải đề và chỉ được cài khi phiên Colab thiếu phiên bản yêu cầu. Bật `ENABLE_PDF_EXTRACTION` khi thực sự cần đưa PDF mới qua pipeline. Giao diện gửi cả 22 câu của một đề vào một lượt `llm.generate()` để vLLM tự phân lô.
