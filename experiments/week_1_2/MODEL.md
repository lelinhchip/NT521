# APPT · Chạy thử mô hình tuần 1 và 2

Lượt CPU dùng Windows, Intel Core Ultra 7 255H và đồ họa Intel tích hợp. Runtime dùng Python 3.10.11, PyTorch 2.8.0+cpu, Transformers 4.55.4 và 8 luồng PyTorch. Thiết bị thực tế là `cpu`. VRAM đỉnh không áp dụng và được ghi `null` trong log của lượt này.

Dùng BERT-base uncased tại revision `86b5e0934494bd15c9632b12f734a8a67f723594` và đối chiếu SHA-256 của `model.safetensors` trước khi chạy. [Trọng số BERT gốc](https://huggingface.co/google-bert/bert-base-uncased/blob/86b5e0934494bd15c9632b12f734a8a67f723594/model.safetensors)

## Tuần 1

Forward qua batch gồm hai cặp train `small-00537` và `small-00001`, lần lượt có nhãn `0 = overfitting` và `1 = correct`. Tensor mã trước và sau sửa cùng có kích thước `[2, 64]`. Đầu ra kích thước `[2]` có giá trị hữu hạn `[-0.01219398, -0.01165737]` và mất 1,024 giây. [Log forward](results/forward_summary.json)

## Tuần 2

Hai cấu hình dùng fold `small-grouped-seed42-v1` với seed 42 và 829/177/177 mẫu train/validation/test. Cả hai chạy đúng một epoch, batch 16, tối đa 64 token mỗi vế, cắt đầu–đuôi, concat, BiLSTM hai lớp, AdamW với LR `5e-5` và giới hạn chuẩn gradient `1.0`. [Manifest](split.json)

Trong log batch đầu, fine-tune có gradient encoder và classifier, còn bản đóng băng có gradient classifier và 0 tham số encoder được huấn luyện. Encoder đóng băng chạy ở chế độ đánh giá để tắt dropout. [Log fine-tune](results/fine_tune_training.log) · [Log đóng băng BERT](results/frozen_training.log)

Log huấn luyện gốc tính F1 cho lớp `correct`. Báo cáo kiểm tra lại dùng F1 của lớp `overfitting` trên toàn bộ validation và test. Mỗi lượt có đúng một ứng viên nên epoch 1 vẫn được chọn. `pilot.py` hiện chọn checkpoint bằng validation F1 của lớp `overfitting` cao nhất, rồi validation BCE thấp nhất và epoch sớm nhất. Chương trình chấm test sau khi tải lại checkpoint đã chọn.

| Cấu hình | Train (giây) | Validation (giây) | Test (giây) | Tổng (giây) | Validation F1 overfitting | Test accuracy | Test F1 overfitting | Test ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Fine-tune](results/fine_tune_checkpoint_validation.json) | 617,426 | 31,030 | 30,343 | 686,523 | 0,6786 | 0,5819 | 0,6542 | 0,5707 |
| [Đóng băng BERT](results/frozen_checkpoint_validation.json) | 164,148 | 29,058 | 22,763 | 221,254 | 0,7080 | 0,5480 | 0,7080 | 0,5432 |

Thời gian trong bảng lấy từ lần chạy gốc. Lần kiểm tra lại xác nhận 177 ID validation và 177 ID test đúng manifest cho mỗi cấu hình. Mọi điểm test trùng chính xác với lần chấm test gốc. [Số đo fine-tune gốc](results/fine_tune_summary.json) · [Số đo đóng băng BERT gốc](results/frozen_summary.json)

Điểm ghi trong các file dự đoán là `P(correct)`. Nhãn dự đoán bằng `1` nếu điểm từ 0,5 trở lên và bằng `0` nếu điểm dưới 0,5. Bản đóng băng xếp toàn bộ 177 mẫu test vào lớp `0` tại ngưỡng này.

Sau khi chạy lệnh huấn luyện, checkpoint nằm trong thư mục lần chạy theo cấu trúc `fine-tune/best.pt` và `frozen/best.pt`. [Fine-tune validation](results/fine_tune_validation_predictions.json) · [Fine-tune test](results/fine_tune_test_predictions.json) · [Đóng băng BERT validation](results/frozen_validation_predictions.json) · [Đóng băng BERT test](results/frozen_test_predictions.json)

Để kiểm tra lại dự đoán trên dữ liệu đã khóa, chạy từ thư mục gốc của repo và giữ biến `$apptRun` từ bước huấn luyện.

```powershell
$apptCheck = Join-Path 'experiments/week_1_2/runs' ('recheck-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
foreach ($mode in @('fine-tune', 'frozen')) {
    .venv/Scripts/python.exe experiments/week_1_2/rescore.py `
        --checkpoint "$apptRun/$mode/best.pt" --output-dir "$apptCheck/$mode"
}
```

[Lệnh tái lập trên Windows](README.md#chạy-lại-trên-windows)

## Lượt chạy thử GPU Tesla T4

Hai lượt ngày 17/11/2026 dùng Linux, Tesla T4, Python 3.13.16, PyTorch 2.11.0+cu130, CUDA 13.0 và Transformers 4.55.4. Seed 42, split 829/177/177, BERT revision, batch 16, max length 64 và siêu tham số chung giữ như pilot CPU. Mỗi lượt chạy một epoch, chọn checkpoint theo validation F1 overfitting, rồi chấm test. [Frozen summary](../../frozen/summary.json) · [Fine-tune summary](../../fine-tune/summary.json)

| Cấu hình | Train (giây) | Validation (giây) | Test (giây) | Tổng (giây) | VRAM allocated đỉnh (MiB) | VRAM reserved đỉnh (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Đóng băng BERT | 6,757 | 1,286 | 1,279 | 21,077 | 706,12 | 792,00 |
| Fine-tune BERT | 19,527 | 1,304 | 1,357 | 26,061 | 2743,81 | 3076,00 |

Tổng thời gian bao gồm các bước tải mô hình, tokenize và lưu/tải checkpoint nên không bằng tổng ba cột train/validation/test. VRAM được lấy từ bộ đếm đỉnh PyTorch của lượt huấn luyện, trước khi tải lại checkpoint để chấm test. [Bảng CSV làm tròn hai chữ số](../../appt_gpu_comparison.csv)

Repo lưu `summary.json`, `used_ids.json` và `test_predictions.json` của mỗi lượt chạy thử GPU ở thư mục gốc `frozen/` và `fine-tune/`. Các tệp này cho phép kiểm tra split và tính lại metric. Checkpoint `best.pt` không được đóng gói trong repo; cần chạy lại các lệnh huấn luyện trong README để tạo checkpoint. Bằng chứng tải checkpoint và CLI đã lưu trong `results/inference_check.json` thuộc lượt CPU; checkpoint GPU chạy thử chưa được kiểm tra tải lại độc lập trong lần rà soát ngày 18/11/2026. Điều này không áp dụng cho checkpoint chính thức tuần 3–4, đã được tải lại và kiểm chứng độc lập ngày 29/11/2026.

> **Lưu ý:** Tài liệu tuần 1–2 ghi lại dữ liệu và giao thức chạy thử lịch sử. Xem [kết quả thực nghiệm chính thức 10 epoch](../week_3_4/RESULTS_20261129.md) và [hồ sơ nghiệm thu](../week_3_4/HANDOFF_20261129.md) cho trạng thái hiện tại.
