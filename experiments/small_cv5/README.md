# APPT Small · 5-fold trên Kaggle

[Trang chính](../../README.md) · [Báo cáo PDF](NT521_APPT_Small_5Fold_Kaggle.pdf) · [Kết quả cũ trên 177 mẫu](../finetune_fix/RESULTS_20261217.md)

## Bổ sung ngày 24/12 · Fine-tune BERT 1e-5

[Phân tích learning rate](lr_20261224_e35a3b2c/README.md) · [Notebook](lr_20261224_e35a3b2c/NT521_Small_5Fold_FineTune_BERT1e-5_Head5e-5_T4x2.ipynb) · [So sánh 4 cấu hình](lr_20261224_e35a3b2c/mean_std_percent.csv) · [Đối chiếu APPT](lr_20261224_e35a3b2c/paper_comparison.csv)

Giảm tốc độ học riêng của BERT xuống 1e-5, giữ BiLSTM và lớp tuyến tính ở 5e-5. Accuracy đạt 70,08%, F1 đạt 73,75%. Bản mới đúng 829 mẫu, bỏ sót 150 và báo nhầm 204. Dùng `python -m experiments.small_cv5.learning_rate` để kiểm tra. Các bảng dưới đây giữ nguyên ba mô hình ngày 23/12.

## Dữ liệu và cách đánh giá ngày 23/12

Ngày 23/12/2026, nhóm chạy TF-IDF + Logistic Regression, APPT Frozen và APPT Fine-tune trên cùng [5 bộ chia](kaggle_20261223/splits) của Small. Có 648 mẫu Overfitting và 535 mẫu Correct. Các đoạn mã trùng nhau sau chuẩn hóa khoảng trắng, kể cả trùng giữa trước và sau sửa, được nối thành 846 nhóm. Mỗi nhóm nằm trọn trong một tập ở từng fold. Cách chia này không đảm bảo tách theo dự án.

- Mỗi fold có 828–829 mẫu train, 118 validation và 236–237 test. Seed 42. TF-IDF chỉ học từ vựng và IDF trên train.
- APPT dùng BERT, BiLSTM, AdamW, learning rate `5e-5`, batch 4, tối đa 512 token và 10 epoch. Chọn Macro-F1 validation cao nhất, sau đó ưu tiên BCE thấp và epoch sớm hơn.
- Gắn cờ Overfitting (0) khi `P(Correct) < 0,5`. Trong [bảng chính](kaggle_20261223/mean_std_percent.csv), mỗi fold có trọng số bằng nhau và độ lệch chuẩn mẫu dùng mẫu số 4.

## Đọc kết quả

[Điểm theo fold](kaggle_20261223/per_fold.csv) · [Biểu đồ](kaggle_20261223/folds.png) · [Chênh lệch từng cặp](kaggle_20261223/paired_deltas_pp.csv) · [Epoch được chọn](kaggle_20261223/validation.csv) · [Lịch sử 100 epoch](kaggle_20261223/epochs.csv)

Bảng sau gộp [dự đoán ngoài tập huấn luyện (OOF)](kaggle_20261223/oof_predictions.csv) của 1.183 mẫu cho từng mô hình. [Điểm gộp](kaggle_20261223/oof_metrics.csv) được tính một lần trên tất cả dự đoán nên có thể khác trung bình của 5 fold.

| Mô hình | Đúng | Phát hiện Overfitting | Bỏ sót | Báo nhầm | Nhận đúng Correct |
|---|---:|---:|---:|---:|---:|
| TF-IDF + LR | 821 | 471 | 177 | 185 | 350 |
| Frozen | 817 | 494 | 154 | 212 | 323 |
| Fine-tune | 769 | 448 | 200 | 214 | 321 |

**Thử nghiệm bổ sung trên CPU.** Giữ nguyên các ID của lần chạy Kaggle và thay đổi đầu vào TF-IDF. Accuracy trung bình đạt 67,54% với mã trước sửa, 68,56% với mã sau sửa và 69,40% với cả hai. [Bảng chi tiết](NT521_TFIDF_5Fold_Kaggle_Splits.csv) dùng thang 0–1. Các số liệu này chỉ áp dụng cho TF-IDF.

## Kiểm tra từ thư mục gốc

```bash
python -m experiments.small_cv5.verify
```

Lệnh kiểm tra ID, nhóm, nhãn, ngưỡng và tính lại 7 chỉ số theo fold, trung bình, độ lệch chuẩn và điểm gộp. Chỉ cần Python 3.10 trở lên và dữ liệu trong repo.

Nguồn là [commit dd048f3](https://github.com/lelinhchip/NT521/tree/dd048f3e0cf618c29a652326b9d16631bac2e464), [cấu hình](kaggle_20261223/config.json) và [môi trường](kaggle_20261223/environment.json) của lần chạy Kaggle `8300b9`, báo cáo `e5facc`. Thư mục lưu các bảng, biểu đồ, bộ chia và cấu hình từ báo cáo. Tệp `epochs.csv` tổng hợp từ 10 tệp `summary.json`. ZIP nguồn không kèm trọng số. Demo suy luận giữ nguyên checkpoint của ngày 17/12.
