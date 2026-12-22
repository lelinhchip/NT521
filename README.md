# NT521 · Dự đoán tính đúng đắn của bản vá Java với APPT

APPT so sánh mã trước và sau khi sửa để phát hiện bản vá **Overfitting** — bản vá vượt qua kiểm thử nhưng vẫn chưa sửa đúng lỗi.

**[Cài đặt Streamlit](demo_streamlit/README.md)** · [Báo cáo thực nghiệm](experiments/finetune_fix/RESULTS_20261217.md) · [Phân tích 12 mẫu sai](experiments/finetune_fix/error_analysis/README.md) · [Tái lập trên Kaggle](experiments/finetune_fix/README.md) · [Dữ liệu và nhãn](experiments/week_1_2/DATA.md)

## Kết quả trên APPT Small · 17/12/2026

Nhóm chia 1.183 mẫu theo mã nguồn (seed 42) thành 829 mẫu train, 177 validation và 177 test. Tiêu chí chọn checkpoint là macro-F1 trên validation.

| Mô hình | Đúng / 177 | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Fine-tune · epoch 3 | **108** | **61,02%** | **65,91%** | **59,79%** | **62,70%** | 0,6151 |
| Frozen · epoch 10 | 97 | 54,80% | 59,34% | 55,67% | 57,45% | **0,6372** |
| TF-IDF + Logistic Regression | 105 | 59,32% | 65,06% | 55,67% | 60,00% | 0,6121 |

Precision, Recall và F1 tính cho **Overfitting (0)**. Với ngưỡng `P(Correct) < 0,5`, Fine-tune phát hiện 58/97 bản vá sai và báo nhầm 30/80 bản vá đúng. Fine-tune dự đoán đúng nhiều hơn TF-IDF 3 mẫu trên một bộ chia. Nhóm chưa chạy 5-fold hoặc Large.

[Bảng gốc](experiments/finetune_fix/results/kaggle_20261217_074726_791595/full/comparison/comparison.csv) · [Ma trận nhầm lẫn và ROC](experiments/finetune_fix/results/kaggle_20261217_074726_791595/charts) · [115 mẫu có ít nhất một dự đoán sai](experiments/finetune_fix/results/kaggle_20261217_074726_791595/full/comparison/error_cases.csv)

## Chạy demo

Trên Windows đã cài môi trường, mở [Run_APPT.cmd](Run_APPT.cmd) để chạy [demo Streamlit](demo_streamlit/README.md).

- **Kết quả nghiên cứu** hiển thị điểm đã lưu, ma trận nhầm lẫn và ROC.
- **Duyệt bản vá** chạy trên CPU với checkpoint ngoài Git. Chọn mẫu A rồi bấm **Phân tích**.

## Tài liệu

- [Bài báo APPT](https://doi.org/10.1109/TSE.2024.3354969) · [Mã gốc](https://github.com/iSEngLab/APPT/tree/7a254a223d1b999117ee6c204aca8089f6f88a75) · [Mô hình của nhóm](code/Model.py) · [Notebook](experiments/finetune_fix/notebooks/NT521_FineTune_Fix_Kaggle.ipynb)
- [Tiến độ nhóm](https://docs.google.com/spreadsheets/d/10j8YRkCXDZDccRd_3zr-J2GQS7307SxriJtSUp04Pww/edit) · [Chạy thử tuần 1–2](experiments/week_1_2/README.md) · [Kết quả trước khi sửa ngày 29/11](experiments/week_3_4/README.md)
