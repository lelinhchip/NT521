# Giao thức so sánh APPT · Tuần 1–2 (chạy thử)

Trên cùng một fold APPT Small, fine-tune BERT có cải thiện F1 của lớp `overfitting` so với đóng băng BERT và TF-IDF + Logistic Regression không? Báo cáo thêm precision, recall, ma trận nhầm lẫn và thời gian huấn luyện APPT. Câu hỏi dựa trên thí nghiệm ablation fine-tuning của nhóm tác giả. [Bài báo APPT](https://wssun.github.io/papers/2024-TSE-APPT.pdf)

## Ba cấu hình

| Cấu hình | Đầu vào và cách học |
|---|---|
| TF-IDF + Logistic Regression | Token unigram và bigram của hai đoạn Java trước/sau vá, có phân biệt vai trò trước/sau. Vocabulary và IDF làm trơn được ước lượng trên train. Vector TF-IDF được chuẩn hóa L2 theo mẫu. Logistic Regression với phạt L2 học trên vector train và nhãn train. |
| APPT đóng băng BERT | Hai đoạn Java được tokenize riêng, giữ phần đầu/đuôi khi quá 64 token. Dùng chung BERT-base uncased, ghép biểu diễn, BiLSTM hai lớp và đầu phân loại. BERT đóng băng và chạy ở chế độ đánh giá. |
| APPT fine-tune BERT | Cùng tiền xử lý, kiến trúc và siêu tham số như bản đóng băng. Trọng số BERT được cập nhật cùng BiLSTM và đầu phân loại. |

## Bộ chia, checkpoint và chỉ số đánh giá

1. Cả ba cấu hình đọc fold `small-grouped-seed42-v1` với seed `42`, gồm 829 train, 177 validation và 177 test. Dùng train để học tham số và validation để chọn checkpoint. Giữ nhóm đoạn mã trùng trong cùng tập. [Manifest ID](split.json) · [Kiểm tra split](DATA.md)
2. Với APPT, ưu tiên checkpoint có F1 `overfitting` cao nhất trên validation, sau đó là BCE thấp nhất và epoch sớm nhất. Hai lượt huấn luyện CPU đã lưu chỉ có một ứng viên epoch 1, được chấm lại trên đủ validation theo metric mới. Mỗi checkpoint được tải lại để đối chiếu dự đoán test. [Log và quy tắc chọn](MODEL.md)
3. Lớp dương khi tính metric là `0 = overfitting`. File dự đoán giữ `score = P(correct)` và lớp `1 = correct`. Điểm từ `0.5` trở lên cho nhãn `1`, điểm thấp hơn cho nhãn `0`. Precision dùng `TP/(TP+FP)`, recall dùng `TP/(TP+FN)`, F1 dùng `2TP/(2TP+FP+FN)`. Mẫu số bằng 0 cho kết quả 0. Thứ tự hàng và cột của ma trận đều là `[overfitting, correct]`, với hàng là nhãn thật và cột là nhãn dự đoán.
4. Tính lại metric từ file dự đoán độc lập của mỗi cấu hình. Kiểm tra ID test trùng khớp manifest, mỗi ID xuất hiện đúng một lần, nhãn thật khớp pickle và nhãn dự đoán đúng với ngưỡng. File thiếu được báo `Chưa có kết quả`.

## Lệnh kiểm tra và chạy lại

Chạy từ thư mục gốc của repo với môi trường Python đã cài trong [hướng dẫn bàn giao](README.md#chạy-lại-trên-windows).

```powershell
.venv/Scripts/python.exe -m unittest -v experiments.week_1_2.test_metrics
.venv/Scripts/python.exe -m experiments.week_1_2.baseline --output-dir experiments/week_1_2/results
.venv/Scripts/python.exe -m experiments.week_1_2.compare_results --output experiments/week_1_2/results/comparison_metrics.json
```

Ca kiểm thử có ma trận `[[2, 3], [1, 1]]` cho lớp `overfitting` precision `2/3`, recall `2/5` và F1 `0,50`. Bài kiểm tra còn kiểm tra thứ hạng ROC-AUC, điểm trùng, ngưỡng đúng `0.5`, một lớp duy nhất và đầu vào sai. [Kiểm thử metric](test_metrics.py)

## Kết quả chạy thử CPU trên 177 mẫu kiểm thử

| Cấu hình | Precision `overfitting` | Recall `overfitting` | F1 `overfitting` | Ma trận nhầm lẫn |
|---|---:|---:|---:|---|
| TF-IDF + Logistic Regression | 65,06% | 55,67% | 60,00% | `[[54, 43], [29, 51]]` |
| APPT đóng băng BERT | 54,80% | 100,00% | 70,80% | `[[97, 0], [80, 0]]` |
| APPT fine-tune BERT | 59,83% | 72,16% | 65,42% | `[[70, 27], [47, 33]]` |

Trên fold này, bản đóng băng xếp toàn bộ 177 mẫu vào lớp `overfitting`, gồm 80 bản vá đúng. Baseline fit 829 mẫu, thu được 35.330 đặc trưng và hội tụ sau 248 bước tối ưu. Các số liệu của ba cấu hình đã được tính lại từ dự đoán có đủ 177 ID test. [Bảng JSON](results/comparison_metrics.json) · [Log baseline](results/baseline_metrics.json) · [Dự đoán baseline](results/baseline_predictions.csv) · [Dự đoán đóng băng](results/frozen_test_predictions.json) · [Dự đoán fine-tune](results/fine_tune_test_predictions.json)

## Kết quả chạy thử GPU Tesla T4 trên cùng 177 mẫu kiểm thử

| Cấu hình | Precision `overfitting` | Recall `overfitting` | F1 `overfitting` | Accuracy | ROC-AUC | Ma trận nhầm lẫn |
|---|---:|---:|---:|---:|---:|---|
| APPT đóng băng BERT | 54,80% | 100,00% | 70,80% | 54,80% | 0,5470 | `[[97, 0], [80, 0]]` |
| APPT fine-tune BERT | 57,85% | 72,16% | 64,22% | 55,93% | 0,5687 | `[[70, 27], [51, 29]]` |

Đã tính lại các metric từ [dự đoán frozen](../../frozen/test_predictions.json) và [dự đoán fine-tune](../../fine-tune/test_predictions.json), kiểm tra đủ 177 ID, nhãn gốc và ngưỡng 0,5. Hai tệp `used_ids.json` trong [frozen](../../frozen/used_ids.json) và [fine-tune](../../fine-tune/used_ids.json) khớp chính xác train/validation/test của manifest. Cả hai lượt GPU chọn epoch 1; validation F1 overfitting lần lượt là 0,7080 và 0,7124. Các số liệu khớp `summary.json` tương ứng.

Lượt GPU ngày 17/11/2026 là lượt riêng với môi trường khác CPU, giữ nguyên seed, split và siêu tham số chung. Không thay thế kết quả CPU 65,42% bằng kết quả GPU 64,22% trong cùng một lượt. Pilot một epoch trên một split chưa đủ để kết luận fine-tune cải thiện APPT; frozen vẫn dự đoán toàn bộ test là overfitting. [Thiết bị, thời gian và VRAM](MODEL.md#lượt-chạy-thử-gpu-tesla-t4)

> **Lưu ý:** Tài liệu tuần 1–2 ghi lại dữ liệu và giao thức chạy thử lịch sử. Xem [kết quả thực nghiệm chính thức 10 epoch](../week_3_4/RESULTS_20261129.md) và [hồ sơ nghiệm thu](../week_3_4/HANDOFF_20261129.md) cho trạng thái hiện tại.
