# NT521 · Dự đoán tính đúng đắn của bản vá Java với APPT

APPT so sánh mã trước và sau sửa để phát hiện bản vá **Overfitting** — bản vá vượt qua kiểm thử nhưng vẫn chưa sửa đúng lỗi.

**[Chạy Streamlit](demo_streamlit/README.md)** · [Báo cáo 5-fold (PDF)](experiments/small_cv5/NT521_APPT_Small_5Fold_Kaggle.pdf) · [Dữ liệu và nhãn](experiments/week_1_2/DATA.md) · [152 lỗi chung và EDA](experiments/error_analysis_cv5/README.md)

## APPT Large công khai · Baseline CPU

Tệp Large trên GitHub và Google Drive của tác giả có **9.939 mẫu**. Bảng 2 của bài báo ghi 49.694 mẫu. [Notebook Kaggle Frozen và Fine-tune](experiments/large/NT521_APPT_Large_Kaggle.ipynb) · [Đối chiếu nguồn và cách chia](experiments/large/README.md) · [Danh sách ID](experiments/large/fold0.csv) · [Dự đoán](experiments/large/results/baseline_predictions.csv)

TF-IDF + Logistic Regression học trên 6.957 mẫu. Với ngưỡng 0,5, mô hình đạt accuracy **92,22%** trên 1.491 mẫu validation và **92,89%** trên 1.491 mẫu test. F1 cho Overfitting trên test là **93,01%**. Kết quả áp dụng cho một bộ chia theo nhóm mã nguồn, seed 42.

## Small · 5-fold theo nhóm · 23/12/2026

1.183 bản vá thuộc 846 nhóm. Mỗi mẫu vào tập test đúng một lần cho mỗi mô hình. Bảng ghi trung bình ± độ lệch chuẩn mẫu theo %, với **Overfitting (0)** là lớp dương.

| Mô hình | Accuracy | Precision | Recall | F1 | Macro-F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| TF-IDF + LR | **69,40 ± 2,36** | **71,77 ± 1,28** | 72,68 ± 4,92 | 72,17 ± 2,82 | **69,06 ± 2,20** | **75,42 ± 3,50** |
| APPT Frozen | 69,06 ± 2,89 | 70,20 ± 3,41 | **76,23 ± 7,38** | **72,87 ± 3,20** | 68,25 ± 3,00 | 74,71 ± 4,13 |
| APPT Fine-tune | 65,01 ± 3,83 | 67,91 ± 4,21 | 69,14 ± 6,64 | 68,33 ± 3,91 | 64,45 ± 4,05 | 68,68 ± 4,94 |

TF-IDF dự đoán đúng 821 mẫu, Frozen đúng 817. Frozen phát hiện thêm 23 bản vá sai nhưng báo nhầm thêm 27 bản vá đúng so với TF-IDF.

[Phương pháp và kiểm tra](experiments/small_cv5/README.md) · [Điểm từng fold](experiments/small_cv5/kaggle_20261223/per_fold.csv) · [3.549 dự đoán](experiments/small_cv5/kaggle_20261223/oof_predictions.csv)

## 152 lỗi chung và EDA Small – Large

Trên Small 5-fold, cả ba mô hình cùng sai **152/1.183 mẫu** (12,85%). Nhóm ghi nhận 94 bản vá đúng bị báo nhầm và 58 bản vá Overfitting bị bỏ sót. [12 mẫu chuyên sâu](experiments/error_analysis_cv5/README.md#12-mẫu-chuyên-sâu) thuộc 12 nhóm, có 22 phép thử Java rút gọn.

Chỉ xét mã sau có ngắn hơn mã trước, quy tắc học trên train đạt **63,82%** trên Small (gộp 5 fold) và **83,23%** trên Large (1.491 mẫu test). Hai bộ có xu hướng ngược chiều. [Xem phân tích](experiments/error_analysis_cv5/README.md) · [PDF](experiments/error_analysis_cv5/NT521_Phan_tich_152_loi_va_EDA.pdf) · [CSV 152 mẫu](experiments/error_analysis_cv5/NT521_152.csv) · [Tải gói kiểm chứng](experiments/error_analysis_cv5/NT521_Du_lieu_va_kiem_chung.zip)

## Small · Một lần chia · 17/12/2026

Bộ chia cũ có 829 mẫu train, 177 validation và 177 test. Demo trực tiếp vẫn dùng checkpoint của lần này. Hai thí nghiệm dùng tập đánh giá khác nhau, nên chênh lệch điểm không đo trực tiếp mức cải thiện của mô hình.

| Mô hình | Đúng / 177 | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Fine-tune · epoch 3 | **108** | **61,02%** | **65,91%** | **59,79%** | **62,70%** | 0,6151 |
| Frozen · epoch 10 | 97 | 54,80% | 59,34% | 55,67% | 57,45% | **0,6372** |
| TF-IDF + Logistic Regression | 105 | 59,32% | 65,06% | 55,67% | 60,00% | 0,6121 |

[12 mẫu của lần chia 17/12](experiments/finetune_fix/error_analysis/README.md) · [Báo cáo 17/12](experiments/finetune_fix/RESULTS_20261217.md) · [Bảng gốc](experiments/finetune_fix/results/kaggle_20261217_074726_791595/full/comparison/comparison.csv) · [Ma trận nhầm lẫn và ROC](experiments/finetune_fix/results/kaggle_20261217_074726_791595/charts) · [115 mẫu có ít nhất một dự đoán sai](experiments/finetune_fix/results/kaggle_20261217_074726_791595/full/comparison/error_cases.csv)

## Chạy demo

Trên Windows đã cài môi trường, mở [Run_APPT.cmd](Run_APPT.cmd) để chạy [demo Streamlit](demo_streamlit/README.md).

- **Kết quả nghiên cứu** gồm 5-fold, 152 lỗi chung, EDA Small – Large, bộ 177 mẫu và phần đối chiếu.
- **Duyệt bản vá** chạy trên CPU với checkpoint ngoài Git. Chọn mẫu A rồi bấm **Phân tích**.

## Tài liệu

- [Bài báo APPT](https://doi.org/10.1109/TSE.2024.3354969) · [Mã gốc](https://github.com/iSEngLab/APPT/tree/7a254a223d1b999117ee6c204aca8089f6f88a75) · [Mô hình của nhóm](code/Model.py) · [Notebook 17/12](experiments/finetune_fix/notebooks/NT521_FineTune_Fix_Kaggle.ipynb)
- [Tiến độ nhóm](https://docs.google.com/spreadsheets/d/10j8YRkCXDZDccRd_3zr-J2GQS7307SxriJtSUp04Pww/edit) · [Chạy thử tuần 1–2](experiments/week_1_2/README.md) · [Kết quả trước khi sửa ngày 29/11](experiments/week_3_4/README.md)
