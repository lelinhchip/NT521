# APPT sau sửa Fine-tune — hướng dẫn sử dụng

## Trạng thái

Đã hoàn thành train/validation/test trên Small trong [Kaggle Version 2](https://www.kaggle.com/code/katelynn1906/fine-tune-fix?scriptVersionId=384042151). Fine-tune chọn epoch 3, Frozen chọn epoch 10 bằng validation. Xem [báo cáo test](RESULTS_20261217.md) và [kết quả gốc](results/kaggle_20261217_074726_791595).

Code tính toán hiện tại khớp payload đã chạy, được đối chiếu bằng [source_manifest.json](source_manifest.json). Tài liệu được cập nhật sau thực nghiệm. Notebook gốc có mã nguồn nhúng, cố định commit nền và checksum: [notebooks/NT521_FineTune_Fix_Kaggle.ipynb](notebooks/NT521_FineTune_Fix_Kaggle.ipynb).

## Phương pháp sửa

`packed_last` che vector padding theo mask, dùng độ dài hợp của hai vế để `pack_padded_sequence`, rồi ghép trạng thái cuối hai chiều của lớp BiLSTM trên cùng. Giữ BERT, phép ghép cat, hai lớp BiLSTM, classifier, loss và dropout như code đã chạy. Mã cũ `legacy_last` được giữ để đọc checkpoint lịch sử.

Bản sửa đồng thời dùng macro-F1 validation để chọn checkpoint; thêm balanced accuracy, số dự đoán mỗi lớp và cờ suy biến. Đây là hai thay đổi của nhóm, chưa phải kết quả đối chứng tách riêng từng thành phần.

## Xem kết quả, không train lại

Thư mục kết quả có `full/` và `smoke/`. `full/config.json` giữ `validation_only=true` vì lệnh huấn luyện ban đầu chỉ chạy đến validation; sau đó bước đánh giá riêng đã chấm test, cập nhật `summary.json` thành `test_evaluated=true` và ghi marker `complete`. Không sửa lại file config gốc để che mất quy trình hai giai đoạn.

Đã có `test_predictions.json` và `comparison/comparison.csv` thì chỉ đọc hoặc tính lại chỉ số. Không chạy lại lệnh evaluate vào cùng thư mục vì chương trình sẽ từ chối ghi đè một lượt test đã hoàn tất.

```bash
python -m unittest -v experiments.finetune_fix.test_regressions experiments.week_1_2.test_metrics
python -m experiments.finetune_fix.verify_results --run-dir experiments/finetune_fix/results/kaggle_20261217_074726_791595 --output experiments/finetune_fix/local_runs/verification.json
```

Lệnh kiểm tra thứ hai dùng dữ liệu và dự đoán đã lưu; không nạp checkpoint hay thực hiện huấn luyện. Logit/probability luôn mang nghĩa P(Correct); nhãn 0 = Overfitting, 1 = Correct.

## Checkpoint và demo CPU trên Minato

Trọng số được sao lưu tại `F:/APPT-checkpoint-backups/kaggle_20261217_074726_791595/{fine-tune,frozen}/best.pt`. Hai file không đưa lên Git; checksum và ZIP nguồn nằm trong [checkpoint_backup.json](results/kaggle_20261217_074726_791595/checkpoint_backup.json).

Từ `F:/NT521-finetune-fix`, trên máy có môi trường đã cài:

```powershell
& F:/APPT/.venv/Scripts/python.exe -m experiments.week_3_4.demo --checkpoint F:/APPT-checkpoint-backups/kaggle_20261217_074726_791595/fine-tune/best.pt --ids small-00009 small-00010 small-00536 small-00538
```

Thay đường dẫn checkpoint bằng `frozen/best.pt` để demo Frozen. Thay các đường dẫn môi trường/repo/backup khi chạy trên máy khác. Các ID minh họa không được diễn giải là một phép đo accuracy mới.

Để kiểm tra lại checksum, nạp checkpoint và đối chiếu bốn mẫu mỗi mô hình với dự đoán GPU đã lưu:

```bash
python -m experiments.finetune_fix.verify_checkpoint_cpu --run-dir experiments/finetune_fix/results/kaggle_20261217_074726_791595 --backup-dir F:/APPT-checkpoint-backups/kaggle_20261217_074726_791595 --output experiments/finetune_fix/local_runs/checkpoint_verification_cpu.json
```

Lượt kiểm chứng khi bàn giao đã khớp 8/8 nhãn; sai lệch xác suất lớn nhất dưới 1e-6, trong ngưỡng 1e-4. Đây là kiểm tra tính nhất quán CPU/GPU trên một số mẫu, không chấm lại toàn bộ test để chọn mô hình.

## Chạy thí nghiệm mới chỉ khi cần

Dùng thư mục output mới; giữ nguyên toàn bộ kết quả lịch sử.

```bash
python -m experiments.finetune_fix.overfit_check --device cuda --output-dir /kaggle/working/appt-smoke-new
python -m experiments.week_3_4.run_kaggle --output /kaggle/working/appt-fixed-new --epochs 10 --batch-size 4 --max-length 512 --learning-rate 5e-5 --sequence-pooling packed_last --checkpoint-metric macro-f1 --validation-only
```

Smoke dùng 16 mẫu train, LR 1e-4, max length 512, tối đa 40 epoch; PASS đòi hỏi đúng >=95%, dự đoán cả hai lớp và BCE giảm >=20%. Không đưa smoke accuracy vào bảng test.

Sau khi chọn cấu hình bằng validation, lệnh chấm test riêng là:

```bash
python -m experiments.finetune_fix.evaluate --run-dir /kaggle/working/appt-fixed-new --device cuda
```

Trong notebook, `RUN_TEST=False` mặc định để xem validation trước; khi đã chốt cấu hình, đổi True và chỉ chạy cell test. Nếu dùng Save & Run All thì phiên bản đó chạy từ đầu theo code đã lưu; sửa code trong editor không thay đổi một lượt nền đã bắt đầu.

Để giữ kết quả trên Kaggle, lưu phiên bản kèm output files và kiểm tra tab Output của đúng phiên bản. Link trực tiếp `/kaggle/working/...` trong cell có thể không phải URL tải hợp lệ. Phiên editor trống không chứng minh output của phiên bản đã lưu bị mất. ZIP đúng của Version 2 có hậu tố `074726-791595`; ZIP `033520-662551` là lượt validation-only cũ.

## Minh chứng phát triển và giới hạn

Các file `results/cpu_train16_max128.json` và `results/verification.json` là kiểm tra trước khi bàn giao, không phải kết quả benchmark chính. Bộ kết quả trong thư mục `kaggle_20261217_074726_791595` mới là lượt train/test cần dùng trong báo cáo sau sửa.

Thực nghiệm mới có một split, một seed, Small; chưa có 5-fold, Large hay cross-project. Không tiếp tục dùng test hiện tại để chọn learning rate/ngưỡng/epoch. Nếu làm đối chứng, dùng train/validation và giữ riêng các chế độ `legacy_last + overfitting-f1`, `packed_last + overfitting-f1`, `packed_last + macro-f1`.
