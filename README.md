# NT521 — Nghiên cứu và thực nghiệm APPT

Đồ án dự đoán bản vá phần mềm Correct hay Overfitting từ mã trước và sau sửa, dựa trên bài báo *APPT: Boosting Automated Patch Correctness Prediction via Fine-Tuning Pre-Trained Models*.

## Kết quả mới nhất: train, validation và test đã hoàn thành

Lượt [Kaggle Version 2](https://www.kaggle.com/code/katelynn1906/fine-tune-fix?scriptVersionId=384042151), ngày 17/12/2026, chạy trên APPT Small gồm 1.183 mẫu, chia train/validation/test 829/177/177. Hai cấu hình APPT chạy đủ 10 epoch, batch 4, tối đa 512 token, seed 42; chọn checkpoint theo macro-F1 validation. Bản sửa xử lý padding/BiLSTM bằng `packed_last`; đây là phiên bản điều chỉnh của nhóm.

| Mô hình | Accuracy test | Precision | Recall | F1 Overfitting | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| TF-IDF + Logistic Regression | 59,32% | 65,06% | 55,67% | 60,00% | 0,6121 |
| APPT Fine-tune sau sửa | 61,02% | 65,91% | 59,79% | 62,70% | 0,6151 |
| APPT Frozen sau sửa | 54,80% | 59,34% | 55,67% | 57,45% | 0,6372 |

Lớp dương là Overfitting (nhãn 0); score là P(Correct). Fine-tune chọn epoch 3, Frozen chọn epoch 10 bằng validation. Cả hai dự đoán được hai lớp trên test. Fine-tune hơn baseline 3/177 mẫu đúng, tương ứng 1,69 điểm phần trăm Accuracy. Frozen có ROC-AUC cao nhất nhưng Accuracy/F1 tại ngưỡng 0,5 thấp hơn.

Đây là kết quả trên một bộ chia đã được dùng trong lượt trước, chưa phải tái lập hiệu năng 5-fold của paper. Nhóm chưa chạy Large hay cross-project. Không dùng kết quả test để chọn lại hyperparameter.

## Tài liệu và minh chứng

| Nội dung | Đường dẫn |
|---|---|
| Báo cáo test sau sửa và giới hạn | [RESULTS_20261217.md](experiments/finetune_fix/RESULTS_20261217.md) |
| Hướng dẫn dùng lại checkpoint và chạy thí nghiệm | [README bản sửa](experiments/finetune_fix/README.md) |
| Notebook Kaggle có mã nguồn đã cố định | [NT521_FineTune_Fix_Kaggle.ipynb](experiments/finetune_fix/notebooks/NT521_FineTune_Fix_Kaggle.ipynb) |
| Kết quả gốc Version 2 | [kaggle_20261217_074726_791595](experiments/finetune_fix/results/kaggle_20261217_074726_791595) |
| Bảng so sánh test | [comparison.csv](experiments/finetune_fix/results/kaggle_20261217_074726_791595/full/comparison/comparison.csv) |
| Tính lại chỉ số và đối chiếu ID/nhãn | [verification.json](experiments/finetune_fix/results/kaggle_20261217_074726_791595/verification.json) |
| Nạp lại checkpoint và đối chiếu CPU/GPU | [checkpoint_verification_cpu.json](experiments/finetune_fix/results/kaggle_20261217_074726_791595/checkpoint_verification_cpu.json) |
| 115 mẫu sai ít nhất một mô hình | [error_cases.csv](experiments/finetune_fix/results/kaggle_20261217_074726_791595/full/comparison/error_cases.csv) |
| ROC và confusion matrix | [Biểu đồ](experiments/finetune_fix/results/kaggle_20261217_074726_791595/charts) |
| Vị trí và checksum checkpoint lưu ngoài Git | [checkpoint_backup.json](experiments/finetune_fix/results/kaggle_20261217_074726_791595/checkpoint_backup.json) |
| Dữ liệu, nhãn và bộ chia cố định | [DATA.md](experiments/week_1_2/DATA.md) |

## Kiểm tra kết quả mà không huấn luyện lại

Dùng môi trường có PyTorch và Transformers 4.55.4; từ thư mục gốc repo:

```bash
python -m unittest -v experiments.finetune_fix.test_regressions experiments.week_1_2.test_metrics
python -m experiments.finetune_fix.verify_results --run-dir experiments/finetune_fix/results/kaggle_20261217_074726_791595 --output experiments/finetune_fix/local_runs/verification.json
```

Không cần checkpoint để tính lại chỉ số từ dự đoán. Muốn demo suy luận cần checkpoint đúng SHA-256 và code bản sửa; xem hướng dẫn. Trọng số và ZIP lớn được giữ ngoài Git.

## Lịch sử thực nghiệm

Kết quả một epoch của tuần 1–2 và lượt 10 epoch ngày 29/11 được giữ nguyên để đối chiếu. Fine-tune ở lượt cũ chỉ dự đoán Overfitting; bảng kết quả đó không thay thế kết quả test sau sửa phía trên.

- [Kết quả ngày 29/11](experiments/week_3_4/RESULTS_20261129.md).
- [Phân tích 12 mẫu sai của lượt cũ](experiments/week_3_4/APPT_ket_qua_va_gioi_han.md).
- [Bàn giao tuần 1–4](experiments/week_3_4/HANDOFF_20261129.md).
- [Môi trường và pilot tuần 1–2](experiments/week_1_2/MODEL.md).

## Tài nguyên

- [Bài báo APPT](https://arxiv.org/abs/2301.12453).
- [Code tác giả tại commit 7a254a2](https://github.com/iSEngLab/APPT/tree/7a254a223d1b999117ee6c204aca8089f6f88a75).
- [Bảng tiến độ nhóm](https://docs.google.com/spreadsheets/d/10j8YRkCXDZDccRd_3zr-J2GQS7307SxriJtSUp04Pww/edit).

Tên hàm, file, nhãn và khóa JSON giữ nguyên để tương thích với dữ liệu và minh chứng. Tài liệu giải thích sử dụng tiếng Việt.
