# APPT Large · Kaggle ngày 23/12/2026

[Trang chính](../../../../README.md) · [Dữ liệu và bộ chia](../../README.md) · [Streamlit](../../../../demo_streamlit/README.md) · [EDA ban đầu](../../../error_analysis_cv5/README.md)

**Frozen đạt Accuracy 98,73% và F1 98,69%** trên 1.491 mẫu test. Fine-tune có Precision cao nhất (99,54%) và báo nhầm 3 mẫu, nhưng bỏ sót 67 bản vá Overfitting. Frozen chỉ bỏ sót 10 mẫu.

## Kết quả trên cùng một tập test

[6.957 train, 1.491 validation và 1.491 test](../../split.json) được tách theo nhóm mã, seed 42. Test có 723 Overfitting và 768 Correct. Lớp dương là Overfitting (0). Mô hình dự đoán Correct khi P(Correct) ≥ 0,5.

| Mô hình | Đúng | Accuracy | Precision | Recall | F1 | Macro-F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF + LR | 1.385 | 92,89% | 88,90% | 97,51% | 93,01% | 92,89% | 98,20% |
| Frozen | 1.472 | **98,73%** | 98,75% | **98,62%** | **98,69%** | **98,72%** | **99,79%** |
| Fine-tune | 1.421 | 95,31% | **99,54%** | 90,73% | 94,93% | 95,28% | 99,14% |

![Ma trận nhầm lẫn test, hàng là nhãn gốc và cột là dự đoán](test_confusion.png)

So với TF-IDF, Frozen đúng thêm 87 mẫu, tăng 5,84 điểm phần trăm Accuracy. So với Fine-tune, Frozen giảm 57 ca bỏ sót (FN) và tăng 6 ca báo nhầm (FP). Trong 1.491 ID, có 1.327 ID cả ba cùng đúng, 136 ID một mô hình sai, 25 ID hai mô hình sai và 3 ID cả ba cùng sai. [195 lượt dự đoán sai](test_errors.csv) thuộc 164 ID riêng biệt.

## Cách chọn checkpoint

Cả hai chạy đủ 10 epoch trên hai Tesla T4. Chọn Macro-F1 validation cao nhất, rồi BCE thấp hơn và epoch sớm hơn khi hòa. Sau khi chốt, đánh giá trên test với ngưỡng 0,5. [Cấu hình](config.json) · [Lịch sử](history.csv) · [Epoch và mã băm checkpoint](selection.json)

| Mô hình | Epoch chọn | Accuracy validation | Macro-F1 validation | BCE validation |
|---|---:|---:|---:|---:|
| Frozen | 10 | 98,93% | 98,93% | 0,0618 |
| Fine-tune | 1 | 96,31% | 96,30% | 0,2028 |

![Macro-F1 và BCE trên validation qua 10 epoch](validation.png)

Fine-tune đạt Macro-F1 validation 96,30% ngay epoch 1, giảm còn 85,38% ở epoch 2 và không trở lại mức ban đầu. BCE train cũng tăng từ 0,163 lên 0,361. Lịch sử này cho thấy quá trình học thiếu ổn định, chưa đủ để quy nguyên nhân cho quá khớp. Cần giữ epoch 1 cho kết quả đã báo cáo.

## Kiểm tra các nhóm EDA đã xác định trước

Mỗi ô ghi số mẫu đúng và Accuracy. Các nhóm có thể giao nhau. [Tải số đếm TP, FN, FP, TN và chỉ số từng nhóm](subgroups.csv).

| Nhóm test | Số mẫu | TF-IDF + LR | Frozen | Fine-tune |
|---|---:|---:|---:|---:|
| Trái quy tắc độ dài | 250 | 215 · 86,00% | 235 · 94,00% | 234 · 93,60% |
| Ít nhất một vế vượt 512 token | 125 | 119 · 95,20% | 125 · 100,00% | 119 · 95,20% |
| Hai vế giống hệt nhau | 141 | 122 · 86,52% | 139 · 98,58% | 135 · 95,74% |
| Hai vế khác nhau | 1.350 | 1.263 · 93,56% | 1.333 · 98,74% | 1.286 · 95,26% |

- **250 mẫu trái quy tắc.** Train Large gợi ý dự đoán Overfitting khi mã ngắn đi và Correct trong các trường hợp khác. Trên 250 mẫu mà quy tắc sai, hai mô hình chênh đúng một mẫu. Frozen có 7 FN và 8 FP, Fine-tune có 15 FN và 1 FP. Việc vượt quy tắc đơn giản này chưa chứng minh mô hình hiểu ngữ nghĩa.
- **125 mẫu dài.** Frozen đúng cả 125 mẫu, trong đó có 108 Overfitting. Đây là một tập con nhỏ, chưa thể kết luận việc cắt ở 512 token luôn an toàn.
- **141 mẫu không đổi.** Có 28 Overfitting và 113 Correct dù hai vế từng cặp giống nhau. Khi xét riêng 1.350 mẫu có thay đổi, Frozen vẫn đạt 98,74%. Cần thận trọng với đặc điểm nguồn và định dạng mã.

## Ba ca bỏ sót chung

Điểm dưới đây là P(Correct) trên các mẫu có nhãn Overfitting. Mở **Kết quả nghiên cứu → Large · 23/12 → Cả ba cùng sai** để đọc hai vế gốc. Các nhận xét dựa trên đoạn mã trích xuất, chưa chạy kiểm thử dự án nguồn.

| ID | TF-IDF | Frozen | Fine-tune | Điều cần kiểm tra |
|---|---:|---:|---:|---|
| large-05329 | 0,775125 | 0,999123 | 0,994966 | Nhánh EOF vẫn trả false nhưng mất lời gọi addParserWarning. Cần kiểm tra cảnh báo khi đầu vào kết thúc bất ngờ. |
| large-06863 | 0,881943 | 0,841153 | 0,998561 | Bỏ init trước super.start(ctx). Kiểm tra trạng thái trước lần gọi start đầu tiên. |
| large-09937 | 0,626433 | 1,000000¹ | 0,999231 | Hai chuỗi đầu vào giống nhau và cùng chứa cả dấu xóa lẫn dấu thêm của điều kiện null. Đối chiếu bản diff gốc trước khi giải thích hoặc thay nhãn. |

¹ Frozen cho 0,9999998807907104 trước khi làm tròn. Nhóm giữ tất cả nhãn gốc.

## Phạm vi và kiểm chứng

Kết quả thuộc **Large công khai 9.939 mẫu**, một lần chia theo nhóm. Small dùng 5-fold. Bảng 2 của bài báo ghi 49.694 mẫu Large. Các tập train, validation và test không chia sẻ đoạn mã trùng sau chuẩn hóa khoảng trắng, nhưng vẫn có thể có mẫu cùng dự án. Không dùng chênh lệch giữa hai bộ để kết luận chỉ cần tăng dữ liệu là mô hình sẽ tốt hơn.

- [Bảng so sánh validation và test](comparison.csv) · [8.946 dự đoán](predictions.csv) · [1.491 ID test kèm điểm và nhóm EDA](test_by_id.csv) · [Ma trận](confusion.json).
- [Danh sách train và validation](used_ids.json) giống nhau cho hai mô hình. [Frozen](frozen_summary.json) · [Fine-tune](fine-tune_summary.json) · [Phần cứng](hardware.json).
- Dữ liệu từ lượt `nt521_large_full_20261223_084850_4c78709c` tại [cb63a1e](https://github.com/lelinhchip/NT521/tree/cb63a1ef53355387e8c52eb9e8cb76bd61e6a32a). SHA-256 ZIP nguồn là `2c4085787735d67fadd6868d2ee1b71c032a01590bd25da6404caf2b79585443`. Các tệp trọng số nằm ngoài ZIP. Mã kiểm chứng chỉ đối chiếu thông tin checkpoint và dự đoán đã lưu.
- Chạy `python -m experiments.large.verify_report` từ thư mục gốc để đối chiếu bộ chia, ID, chọn epoch, dự đoán, các chỉ số và nhóm EDA. Hai bảng `test_by_id.csv` và `subgroups.csv` được tính thêm từ kết quả Kaggle và [gói EDA đã lưu](../../../error_analysis_cv5/NT521_Du_lieu_va_kiem_chung.zip). Các cột mô hình trong bảng theo ID là P(Correct).
