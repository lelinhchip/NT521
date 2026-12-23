# APPT Large công khai · 9.939 mẫu

## Đối chiếu với bài báo

[Bảng 2 của bài báo APPT](https://wssun.github.io/papers/2024-TSE-APPT.pdf#page=7) mô tả bộ Large được lọc từ RepairThemAll và ManySStuBs4J. Hai nguồn dữ liệu tác giả công bố cung cấp cùng một tệp [data_code_large.pkl](../../dataset/Large/data_code_large.pkl).

| Nguồn | Overfitting (0) | Correct (1) | Tổng |
|---|---:|---:|---:|
| Bài báo, dòng Large – Our Study | 24.105 | 25.589 | 49.694 |
| [GitHub APPT](https://github.com/iSEngLab/APPT/tree/7a254a223d1b999117ee6c204aca8089f6f88a75/dataset/Large) và [dataset.zip trên Google Drive](https://drive.google.com/file/d/1l79chMLrwZCbG2TS4330AiUiLABlwysL/view?usp=sharing) | 4.821 | 5.118 | 9.939 |

Cả 11 tệp Large trong ZIP khớp SHA-256 với bản GitHub. SHA-256 của tệp chính là `8b2c92f2822f886d00e41930d93dbeef757ad0b1cef5bce514251bbe58242d5e`. [Mã băm 10 tệp train/test](upstream_sha256.json).

9.939 gần bằng một phần năm của 49.694. Chưa có bằng chứng xác nhận tác giả đã phát hành riêng một fold của bộ lớn hơn. Mỗi cặp train/test gốc khi ghép lại có đúng 9.939 dòng. Gộp riêng 5 tập test cũng khớp tệp chính, kể cả số lần lặp của từng bộ ba mã trước vá, mã sau vá và nhãn. Cộng cả 5 cặp train/test sẽ đếm mỗi dòng 5 lần. [Kết quả đối chiếu từng fold](upstream_folds.json).

## Kiểm tra và chia tập

Mọi dòng có đủ hai đoạn mã và nhãn hợp lệ. Có 310 dòng lặp ngoài lần xuất hiện đầu tiên của mỗi cặp mã, tăng lên 315 sau khi chuẩn hóa khoảng trắng. Không có cặp trùng mang nhãn mâu thuẫn. Có 1.027 dòng mà hai vế giống hệt nhau, gồm 191 nhãn 0 và 836 nhãn 1. Nhóm giữ nguyên toàn bộ dòng và nhãn để đối chiếu với nguồn. [Báo cáo kiểm tra](audit.json).

Mỗi fold gốc có 57–76 cặp mã trùng nguyên văn giữa train và test. Nhóm áp dụng [cách chia của Small](../week_1_2/data.py) cho toàn bộ 9.939 dòng, seed 42, mục tiêu 70/15/15. Hai mẫu có chung đoạn mã sau chuẩn hóa khoảng trắng được nối thành nhóm, kể cả khi đoạn mã đổi vai trò trước/sau vá. Mỗi nhóm liên thông thuộc đúng một tập.

| Tập | Số mẫu | Overfitting (0) | Correct (1) | Số nhóm |
|---|---:|---:|---:|---:|
| Train | 6.957 | 3.375 | 3.582 | 6.588 |
| Validation | 1.491 | 723 | 768 | 1.413 |
| Test | 1.491 | 723 | 768 | 1.414 |

[split.json](split.json) lưu ID theo `train`, `val` và `test`. [fold0.csv](fold0.csv) ghi mỗi ID một lần, với `large-00001` ứng với dòng đầu của tệp chính. Không cặp tập nào chia sẻ đoạn mã đã chuẩn hóa. Dữ liệu thiếu ID dự án và ID lỗi nên vẫn có thể có mẫu cùng dự án hoặc cùng lỗi ở nhiều tập.

## Baseline CPU

[TF-IDF + Logistic Regression L2](../week_1_2/baseline.py) dùng unigram và bigram riêng cho mỗi vế. Từ vựng 264.264 đặc trưng, IDF và trọng số mô hình đều học từ train. Mô hình hội tụ sau 699 bước. Hai lần chạy CPU mất khoảng 93 giây mỗi lần và cho cùng SHA-256 của [tệp dự đoán](results/baseline_predictions.csv).

| Tập | Đúng | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Validation | 1.375/1.491 | 92,22% | 88,56% | 96,40% | 92,32% | 0,9822 |
| Test | 1.385/1.491 | 92,89% | 88,90% | 97,51% | 93,01% | 0,9820 |

Điểm là `P(Correct)`. Khi điểm dưới 0,5, mô hình dự đoán Overfitting (0), lớp dùng để tính precision, recall và F1. Trên test, mô hình phát hiện 705/723 bản vá Overfitting và báo nhầm 88/768 bản vá Correct. [Chỉ số và ma trận nhầm lẫn](results/baseline_metrics.json).

**Giới hạn diễn giải.** Trong train, độ dài trung vị của mã trước vá là 912 ký tự cho nhãn 0 và 338 cho nhãn 1. Đoạn sau vá ngắn hơn đoạn trước vá ở 3.054/3.375 mẫu nhãn 0 và 792/3.582 mẫu nhãn 1. Sự khác biệt này có thể giúp mô hình phân loại theo đặc điểm dữ liệu. Kết quả chỉ phản ánh bộ chia công khai trên đây và chưa xác nhận hiệu năng trên 49.694 mẫu của bài báo.

## Tái lập từ thư mục gốc

Nhóm chạy bằng Python 3.12.14 và NumPy 2.3.5. Dùng thư mục đầu ra riêng để giữ nguyên kết quả đã lưu.

```powershell
python -m pip install numpy==2.3.5
python -m experiments.large.data
python -m unittest -v experiments.week_1_2.test_metrics experiments.large.test_large
python -m experiments.week_1_2.baseline --dataset large --output-dir experiments/week_1_2/runs/large-cpu
```

Thêm `--write` vào lệnh `python -m experiments.large.data` để tạo lại split, CSV và báo cáo kiểm tra. Nếu có bản clone APPT gốc và ZIP từ liên kết trên, chạy thêm lệnh sau để đối chiếu nguồn. Có thể bỏ `--archive` khi chỉ kiểm tra các fold của GitHub.

```powershell
python -m experiments.large.check_folds F:\APPT\dataset\Large --archive .\appt-author-dataset.zip
```
