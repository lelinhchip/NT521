# Thực nghiệm APPT Small · 17/12/2026

[Trang chính](../../README.md) · [Báo cáo test](RESULTS_20261217.md) · [Phân tích 12 mẫu sai](error_analysis/README.md) · [Demo Streamlit](../../demo_streamlit/README.md) · [Kaggle phiên bản 2](https://www.kaggle.com/code/katelynn1906/fine-tune-fix?scriptVersionId=384042151)

Nhóm dùng `packed_last` để bỏ phần đệm ở BiLSTM và chọn checkpoint theo macro-F1 trên validation. Nếu bằng điểm, ưu tiên BCE thấp hơn rồi epoch sớm hơn. Fine-tune chọn epoch 3, Frozen chọn epoch 10. Hai thay đổi được áp dụng cùng lúc nên chưa tách được đóng góp của từng thay đổi.

## Kiểm tra kết quả đã lưu

Từ thư mục gốc, dùng [môi trường Python của demo](../../demo_streamlit/README.md). Chạy bằng Python của môi trường đó. Hai lệnh dưới đây không cần checkpoint.

```bash
python -m unittest -v experiments.finetune_fix.test_regressions experiments.week_1_2.test_metrics
python -m experiments.finetune_fix.verify_results --run-dir experiments/finetune_fix/results/kaggle_20261217_074726_791595 --output experiments/finetune_fix/local_runs/verification.json
```

Lệnh thứ hai kiểm tra mã tính toán trong [manifest](source_manifest.json), ID, nhãn, điểm, epoch và chỉ số. Xem [biên bản kiểm chứng](results/kaggle_20261217_074726_791595/verification.json). Chỉ [thư mục Kaggle](results/kaggle_20261217_074726_791595) chứa kết quả dùng cho báo cáo.

## Kiểm tra checkpoint trên CPU

Dùng [hướng dẫn lấy trọng số](../../demo_streamlit/README.md) và [mã SHA-256](results/kaggle_20261217_074726_791595/checkpoint_backup.json). Ví dụ PowerShell sau dùng biến `APPT_CHECKPOINT_DIR` trỏ tới thư mục chứa `fine-tune` và `frozen`.

```powershell
python -m experiments.week_3_4.demo --checkpoint "$env:APPT_CHECKPOINT_DIR/fine-tune/best.pt" --ids small-00453 small-00809 small-01009
python -m experiments.finetune_fix.verify_checkpoint_cpu --run-dir experiments/finetune_fix/results/kaggle_20261217_074726_791595 --backup-dir "$env:APPT_CHECKPOINT_DIR" --output experiments/finetune_fix/local_runs/checkpoint_verification_cpu.json
```

[Đối chiếu CPU/GPU ban đầu](results/kaggle_20261217_074726_791595/checkpoint_verification_cpu.json) dùng 4 mẫu mỗi mô hình. Bộ kiểm tra Streamlit dùng 5 mẫu mỗi mô hình. Đây là kiểm tra tính nhất quán, còn Accuracy được tính trên 177 mẫu test.

## Tái lập trên Kaggle

[Notebook](notebooks/NT521_FineTune_Fix_Kaggle.ipynb) chứa mã nguồn của lượt chạy gốc. Mặc định `RUN_TEST=False`. Chốt cấu hình trên validation trước khi bật phần test. Để chạy bằng dòng lệnh, dùng GPU, thư mục đầu ra mới và chạy từ gốc repo.

```bash
python -m experiments.finetune_fix.overfit_check --device cuda --output-dir /kaggle/working/appt-smoke-new
python -m experiments.week_3_4.run_kaggle --output /kaggle/working/appt-fixed-new --epochs 10 --batch-size 4 --max-length 512 --learning-rate 5e-5 --sequence-pooling packed_last --checkpoint-metric macro-f1 --validation-only
```

Bước đầu kiểm tra khả năng học trên 16 mẫu train. Sau khi chọn xong checkpoint, chỉ chấm test một lần cho thư mục mới.

```bash
python -m experiments.finetune_fix.evaluate --run-dir /kaggle/working/appt-fixed-new --device cuda
```

`full/config.json` lưu cấu hình giai đoạn huấn luyện đến validation. Kiểm tra `test_evaluated` trong `summary.json` và trạng thái `complete` trong `test_evaluation_started.json` để xác nhận bước test riêng đã xong. Giữ nguyên đầu ra cũ khi chạy thí nghiệm tiếp theo.
