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
| `gradio_demo.py` | Giao diện thử nghiệm nạp đề, giải và chấm bằng M1. |
| `gradio_pipeline_test.ipynb` | Khởi chạy giao diện Gradio trên Colab. |

Đầu ra các lần chạy cũ đã được bỏ khỏi notebook khi đưa lên GitHub. Dữ liệu, checkpoint và trọng số mô hình cần được cung cấp riêng theo đường dẫn cấu hình trong notebook. Notebook demo hiện sử dụng bố cục Google Drive riêng của dự án, trong đó `gradio_demo.py` và thư mục `Extraction_pipeline` nằm cùng thư mục; cần giữ bố cục đó hoặc chỉnh đường dẫn trước khi chạy. Giao diện demo dùng M1, còn M1-Aug là cấu hình có kết quả tốt nhất trong báo cáo.
