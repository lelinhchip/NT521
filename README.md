# NT521 · Dự đoán tính đúng đắn của bản vá Java với APPT

APPT so sánh mã trước và sau sửa để phát hiện bản vá **Overfitting** — bản vá vượt qua kiểm thử nhưng vẫn chưa sửa đúng lỗi.

**[Chạy Streamlit](demo_streamlit/README.md)** · [Báo cáo gốc 23/12 (PDF)](experiments/small_cv5/NT521_APPT_Small_5Fold_Kaggle.pdf) · [Dữ liệu và nhãn](experiments/week_1_2/DATA.md) · [152 lỗi chung và EDA](experiments/error_analysis_cv5/README.md)

## Small · 5-fold theo nhóm · 24/12/2026

**Fine-tune 1e-5 dự đoán đúng 829/1.183 bản vá**, tăng 60 mẫu so với Fine-tune 5e-5. Nhóm chỉ giảm tốc độ học BERT. BiLSTM và lớp tuyến tính giữ 5e-5. Cả bốn cấu hình dùng cùng 846 nhóm mã và 5 bộ chia.

| Mô hình | Accuracy | Precision | Recall | F1 | Macro-F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| **Fine-tune 1e-5** | **70,08 ± 2,02** | 70,95 ± 1,51 | **76,85 ± 3,75** | **73,75 ± 2,14** | **69,45 ± 1,97** | **76,32 ± 2,50** |
| Fine-tune 5e-5 | 65,01 ± 3,83 | 67,91 ± 4,21 | 69,14 ± 6,64 | 68,33 ± 3,91 | 64,45 ± 4,05 | 68,68 ± 4,94 |
| Frozen | 69,06 ± 2,89 | 70,20 ± 3,41 | 76,23 ± 7,38 | 72,87 ± 3,20 | 68,25 ± 3,00 | 74,71 ± 4,13 |
| TF-IDF + LR | 69,40 ± 2,36 | **71,77 ± 1,28** | 72,68 ± 4,92 | 72,17 ± 2,82 | 69,06 ± 2,20 | 75,42 ± 3,50 |

Trung bình ± độ lệch chuẩn mẫu theo %, lớp dương Overfitting (0). Bản 1e-5 bỏ sót ít hơn 50 bản vá sai và giảm 10 cảnh báo nhầm so với bản 5e-5. So với Frozen, lợi thế chỉ là 12 mẫu đúng. Số dự đoán sai với điểm từ 0,90 cho lớp được chọn tăng từ 90 lên 273.

[Ảnh hưởng của learning rate](experiments/small_cv5/lr_20261224_e35a3b2c/README.md) · [Notebook T4 × 2](experiments/small_cv5/lr_20261224_e35a3b2c/NT521_Small_5Fold_FineTune_BERT1e-5_Head5e-5_T4x2.ipynb) · [PDF](experiments/small_cv5/lr_20261224_e35a3b2c/NT521_Small_5Fold_Ket_qua_FineTune_1e-5.pdf) · [4.732 dự đoán](experiments/small_cv5/lr_20261224_e35a3b2c/oof_predictions.csv) · [Kết quả gốc 23/12](experiments/small_cv5/README.md)

### Đối chiếu với APPT trên Small

| Small · đối chiếu Bảng VII | Accuracy | F1 |
|---|---:|---:|
| APPT bỏ fine-tuning | 69,63% | 71,54% |
| APPT đầy đủ | 79,72% | 81,76% |
| NT521 Fine-tune 1e-5 | 70,08% | 73,75% |

Bản 1e-5 thấp hơn APPT đầy đủ 9,64 điểm Accuracy và 8,01 điểm F1. Cách chia và huấn luyện khác nhau. [Bảng VII](https://wssun.github.io/papers/2024-TSE-APPT.pdf#page=13) · [Đối chiếu đầy đủ Small và Large](experiments/small_cv5/lr_20261224_e35a3b2c/paper_comparison.csv)

## Large công khai · 23/12/2026

9.939 bản vá, gồm 6.957 train, 1.491 validation và 1.491 test. Chia theo nhóm mã, seed 42. Lớp dương là Overfitting (0). [Bảng 2 của bài báo ghi 49.694 mẫu](experiments/large/README.md).

| Mô hình | Đúng / 1.491 | Accuracy | Precision | Recall | F1 | FN | FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF + LR | 1.385 | 92,89% | 88,90% | 97,51% | 93,01% | 18 | 88 |
| Frozen · epoch 10 | **1.472** | **98,73%** | 98,75% | **98,62%** | **98,69%** | **10** | 9 |
| Fine-tune · epoch 1 | 1.421 | 95,31% | **99,54%** | 90,73% | 94,93% | 67 | **3** |

Frozen đúng thêm 87 mẫu so với TF-IDF. Fine-tune báo nhầm ít nhất nhưng bỏ sót 67 bản vá sai. Trong 250 mẫu trái quy tắc độ dài, Frozen đúng 235, Fine-tune đúng 234 và TF-IDF đúng 215.

[Báo cáo Large và 3 ca sai chung](experiments/large/results/kaggle_20261223_4c78709c/README.md) · [Bảng so sánh](experiments/large/results/kaggle_20261223_4c78709c/comparison.csv) · [Dự đoán theo ID](experiments/large/results/kaggle_20261223_4c78709c/test_by_id.csv) · [Notebook Kaggle](experiments/large/NT521_APPT_Large_Kaggle.ipynb) · [Bộ chia](experiments/large/fold0.csv) · [TF-IDF gốc](experiments/large/results/baseline_predictions.csv)

## 152 lỗi chung và EDA Small – Large

Trên Small 5-fold ngày 23/12, TF-IDF, Frozen và Fine-tune 5e-5 cùng sai **152/1.183 mẫu** (12,85%). Nhóm ghi nhận 94 bản vá đúng bị báo nhầm và 58 bản vá Overfitting bị bỏ sót. [12 mẫu chuyên sâu](experiments/error_analysis_cv5/README.md#12-mẫu-chuyên-sâu) thuộc 12 nhóm, có 22 phép thử Java rút gọn.

Fine-tune 1e-5 [sửa đúng 13/152 mẫu](experiments/small_cv5/lr_20261224_e35a3b2c/NT521_Small_152_loi_sau_FineTune.csv). Còn 139 mẫu cả bốn cấu hình cùng sai.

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

- **Duyệt bản vá** cho phép tìm theo ID trong 1.183 mẫu Small hoặc 9.939 mẫu Large. Bốn thẻ hiển thị dự đoán 5-fold đã lưu. Bật **Mở nhãn thật** để xem mô hình nào đúng.
- **Small · CPU trực tiếp** và **Nhập mã Java** dùng checkpoint ngày 17/12 ngoài Git. Sau khi bấm **Phân tích**, mở **Bên trong mô hình** để xem quá trình suy luận.
- **Kết quả nghiên cứu** gồm Small và Large 5-fold, Learning rate, 152 lỗi chung, EDA và đối chiếu với APPT. Hai lần chia tập cố định nằm trong **Lịch sử thực nghiệm**.

## Tài liệu

- [Bài báo APPT](https://doi.org/10.1109/TSE.2024.3354969) · [Mã gốc](https://github.com/iSEngLab/APPT/tree/7a254a223d1b999117ee6c204aca8089f6f88a75) · [Mô hình của nhóm](code/Model.py) · [Notebook 17/12](experiments/finetune_fix/notebooks/NT521_FineTune_Fix_Kaggle.ipynb)
- [Tiến độ nhóm](https://docs.google.com/spreadsheets/d/10j8YRkCXDZDccRd_3zr-J2GQS7307SxriJtSUp04Pww/edit) · [Chạy thử tuần 1–2](experiments/week_1_2/README.md) · [Kết quả trước khi sửa ngày 29/11](experiments/week_3_4/README.md)
