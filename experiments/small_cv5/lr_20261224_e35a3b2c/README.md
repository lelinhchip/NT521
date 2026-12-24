# Small 5-fold · Tác động của tốc độ học BERT

[Trang chính](../../../README.md) · [Notebook T4 × 2](NT521_Small_5Fold_FineTune_BERT1e-5_Head5e-5_T4x2.ipynb) · [Báo cáo PDF](NT521_Small_5Fold_Ket_qua_FineTune_1e-5.pdf) · [Kết quả gốc 23/12](../kaggle_20261223) · [ZIP Kaggle](nt521_small_lr1e5_full_20261223_173044_e35a3b2c_report-c4891f.zip)

**Giảm tốc độ học BERT từ 5e-5 xuống 1e-5 giúp dự đoán đúng thêm 60 trong 1.183 bản vá.** So với Fine-tune cũ, mô hình mới tăng 5,07 điểm phần trăm Accuracy và 5,42 điểm F1. Đây là thí nghiệm bổ sung sau khi nhóm xem kết quả ban đầu. Giữ cả hai cấu hình để đối chiếu.

## Thiết kế đối chứng

- Huấn luyện lại BERT-base-uncased từ cùng bộ trọng số ban đầu ở từng fold. BiLSTM hai tầng và lớp tuyến tính giữ tốc độ học 5e-5. AdamW cập nhật riêng 109.482.240 tham số BERT và 5.251.585 tham số phía sau.
- Dùng lại [5 bộ chia](../kaggle_20261223/splits) của 846 nhóm mã. Seed 42, batch 4, 512 token mỗi vế, dropout 0,5, giới hạn chuẩn gradient 1,0 và 10 epoch. GPU 0 chạy fold 1, 3, 5. GPU 1 chạy fold 2, 4.
- Mỗi fold có 118 mẫu validation. Chọn Macro-F1 validation cao nhất, khi hòa ưu tiên BCE thấp rồi epoch sớm. Sau khi khóa đủ 5 checkpoint, chấm trên 236–237 mẫu test mỗi fold. Nhãn dương là Overfitting (0) khi P(Correct) dưới 0,5.
- [Cấu hình](config.json) · [Môi trường](environment.json) · [Lịch sử huấn luyện](epochs.csv) · [Validation](validation.csv) · [Điểm từng fold](per_fold.csv)

## Ảnh hưởng của learning rate

| Fold | Epoch 5e-5 → 1e-5 | Accuracy cũ | Accuracy mới | Δ Accuracy (điểm %) | Đúng thêm |
|---|---:|---:|---:|---:|---:|
| 1 | 2 → 5 | 60,76% | 73,42% | +12,66 | +30 |
| 2 | 1 → 10 | 62,87% | 67,93% | +5,06 | +12 |
| 3 | 8 → 10 | 66,53% | 69,92% | +3,39 | +8 |
| 4 | 10 → 8 | 70,76% | 69,49% | −1,27 | −3 |
| 5 | 10 → 4 | 64,14% | 69,62% | +5,49 | +13 |

![Accuracy, F1 test và Macro-F1 validation của các cấu hình](comparison.png)

**Khả năng phát hiện lỗi.** Recall tăng ở cả 5 fold. Bản mới bỏ sót 150 thay vì 200 bản vá sai và báo nhầm 204 thay vì 214 bản vá đúng. Trong [bảng ghép theo ID](matched_samples.csv), 199 mẫu chuyển từ sai sang đúng và 139 mẫu chuyển từ đúng sang sai. Riêng fold 1 đóng góp một nửa mức tăng ròng. [Chênh lệch từng cặp](paired_deltas_pp.csv) tính trước khi làm tròn.

**Mức độ ổn định.** Độ lệch chuẩn Accuracy giữa các fold giảm từ 3,83 xuống 2,02 điểm. Macro-F1 validation trung bình tại checkpoint được chọn tăng từ 70,42% lên 73,70% nhưng chỉ tăng ở fold 2 và 5. Frozen đạt 76,21% trên cùng chỉ số validation. Tốc độ học nhỏ hơn giảm quy mô mỗi bước cập nhật BERT khi các yếu tố khác giữ nguyên. Kết quả phù hợp với giả thuyết này, nhưng nhóm chưa đo mức thay đổi biểu diễn bên trong BERT.

**Độ tin cậy.** Với bản 1e-5, BCE train trung bình giảm từ 0,653 xuống 0,274 qua 10 epoch, còn BCE validation tăng từ 0,616 tại epoch 2 lên 1,096 tại epoch 10. Đây là dấu hiệu quá khớp. Trên test gộp, số lần gán điểm ít nhất 0,90 cho lớp dự đoán sai tăng từ 90 lên 273. Brier score, trung bình bình phương sai số của P(Correct), tăng từ 0,250 lên 0,267. Chỉ số thấp hơn tốt hơn. Điểm phân loại cao hơn chưa đảm bảo xác suất chính xác hơn.

**So với Frozen.** Fine-tune 1e-5 có Accuracy cao hơn ở 4/5 fold, F1 cao hơn ở 3/5 fold và đúng thêm 12 mẫu. Khoảng 95% cho chênh lệch Accuracy gộp là −1,86 đến +3,79 điểm so với Frozen và +1,75 đến +8,35 điểm so với Fine-tune cũ. Lấy mẫu lại theo nhóm mã trong từng fold 10.000 lần, giữ cặp dự đoán cùng ID. Các khoảng này chưa tính biến động khi đổi seed huấn luyện. Cần lặp nhiều seed trước khi khẳng định lợi thế trước Frozen.

## Đối chiếu với bài báo APPT

[Bảng VII của Zhang và cộng sự](https://wssun.github.io/papers/2024-TSE-APPT.pdf#page=13) · [CSV Small và Large](paper_comparison.csv) · [Trung bình và độ lệch chuẩn](mean_std_percent.csv)

| Small · trung bình 5 fold | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| APPT bỏ fine-tuning | 69,63% | 67,67% | 81,35% | 71,54% | 71,77% |
| NT521 Frozen | 69,06% | 70,20% | 76,23% | 72,87% | 74,71% |
| APPT đầy đủ | 79,72% | 80,84% | 83,17% | 81,76% | 82,55% |
| NT521 Fine-tune 5e-5 | 65,01% | 67,91% | 69,14% | 68,33% | 68,68% |
| **NT521 Fine-tune 1e-5** | **70,08%** | **70,95%** | **76,85%** | **73,75%** | **76,32%** |

Trên Small, Fine-tune mới cao hơn Frozen về Accuracy trung bình 1,01 điểm, cùng chiều với bài báo (+10,09 điểm). Khoảng cách với APPT đầy đủ còn 9,64 điểm Accuracy và 8,01 điểm F1. Biến thể bỏ fine-tuning là mốc gần nhất với Frozen. Các fold của tác giả chưa được xác nhận trùng với nhóm. Nhóm dùng AdamW, batch 4, 10 epoch và giữ cả đầu lẫn cuối chuỗi. Bài báo mô tả Adam, batch 16, tối đa 50 epoch và giữ phần đầu.

Trên [Large](../../large/README.md), bài báo dùng 49.694 mẫu và 5 fold, nhóm dùng 9.939 mẫu và một lần chia. Kết quả Fine-tune 95,31% Accuracy của nhóm thuộc cấu hình BERT 5e-5. Chưa đánh giá 1e-5 trên Large.

## 152 lỗi gốc và kết quả mới

| Tập được xét | Số mẫu |
|---|---:|
| TF-IDF, Frozen và Fine-tune 5e-5 cùng sai ngày 23/12 | 152 |
| Trong 152 mẫu, Fine-tune 1e-5 sửa đúng 9 Overfitting và 4 Correct | 13 |
| Cả bốn cấu hình cùng sai | 139 |
| TF-IDF, Frozen và Fine-tune 1e-5 cùng sai | 176 |

139 mẫu còn sai trong nhóm gốc và 37 mẫu khác tạo thành 176 lỗi của bộ ba mới. [Đối chiếu 152 mẫu](NT521_Small_152_loi_sau_FineTune.csv) · [Phân tích 12 ca gốc](../../error_analysis_cv5/README.md) · [1.183 dự đoán mới](new_oof_predictions.csv) · [4.732 dự đoán](oof_predictions.csv) · [Điểm gộp theo ID](oof_metrics.csv)

## Kiểm tra và chạy lại

Từ thư mục gốc, chạy `python -m experiments.small_cv5.learning_rate` để đối chiếu ZIP, ID, bộ chia, checkpoint đã chọn, 7 chỉ số, lỗi chung và bảng so sánh. Dùng Python 3.10 trở lên, không cần GPU. Thêm `--bootstrap` để tính lại các khoảng 95% bằng NumPy với seed 521. Mỗi fold có trọng số bằng nhau trong bảng chính. Điểm gộp theo ID có thể khác, đặc biệt với ROC-AUC vì điểm từ các fold có thể khác thang.

Để huấn luyện lại, nhập notebook vào Kaggle, bật Internet và T4 × 2, giữ `SMOKE = False` và `RESUME_FROM = ""`. Notebook đã nhúng dữ liệu và bộ chia. Chọn **Save Version → Save & Run All**. ZIP báo cáo không chứa trọng số. Giữ riêng năm tệp `best.pt`. Demo dự đoán trực tiếp vẫn dùng checkpoint của lần chia 17/12.
