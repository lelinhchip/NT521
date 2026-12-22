# APPT · Lượt chạy ngày 29/11/2026

> Lưu trữ trước khi sửa Fine-tune. Dùng [bảng ngày 17/12](../finetune_fix/RESULTS_20261217.md) và [demo Streamlit](../../demo_streamlit/README.md) cho báo cáo hiện tại.

[Báo cáo 29/11](RESULTS_20261129.md) · [Bàn giao tuần 1–4](HANDOFF_20261129.md) · [Phân tích 12 mẫu sai](APPT_ket_qua_va_gioi_han.md)

## Kết quả trước khi sửa Fine-tune

Cả hai cấu hình chạy 10 epoch trên Tesla T4. Nhóm chọn Fine-tune ở epoch 1 và Frozen ở epoch 6. Fine-tune dự đoán cả 177 bản vá là Overfitting. [Bảng kết quả](results/kaggle_20261129_041839/recomputed/comparison.csv) · [Kiểm chứng checkpoint](results/kaggle_20261129_041839/recomputed/checkpoint_verification.json)

- [Kiểm tra dữ liệu](results/data_audit.json) ghi nhận 6 cặp trùng nguyên bản và 13 cặp trùng sau chuẩn hóa. Có 17 mẫu bị cắt ở giới hạn 512 token.
- [Kết quả thử một epoch](results/pilot_gpu_verified/comparison.csv) và [demo CPU](results/demo_cpu_pilot.json) thuộc giai đoạn chạy thử.
- [Quy trình kiểm tra trên Windows](HANDOFF_20261129.md) · [Đối chiếu demo GPU và CPU](DEMO_VERIFICATION_20261129.md)

<details>
<summary>Chạy lại cấu hình cũ trên Kaggle và xuất biểu đồ</summary>

Bật GPU và Internet, trỏ `repo` đến bản clone. Hai tham số `legacy_last` và `overfitting-f1` giữ cấu hình ngày 29/11 khi dùng mã hiện tại.

```python
import sys, subprocess
from datetime import datetime
from pathlib import Path
repo = Path("/kaggle/working/NT521-w34")
run_dir = "/kaggle/working/appt-results-" + datetime.now().strftime("%Y%m%d-%H%M%S")
subprocess.run([sys.executable,"-u","-m","experiments.week_3_4.run_kaggle","--output",run_dir,"--epochs","10","--batch-size","4","--max-length","512","--sequence-pooling","legacy_last","--checkpoint-metric","overfitting-f1"],cwd=repo,check=True)
```

Dùng cùng phiên Kaggle để xuất biểu đồ và kiểm tra hai mẫu bằng checkpoint vừa tạo.

```python
from pathlib import Path
r = Path(run_dir)
subprocess.run([sys.executable,"-m","experiments.week_3_4.charts","--metrics",str(r/"comparison/metrics.json"),"--baseline",str(r/"baseline/baseline_predictions.csv"),"--fine",str(r/"fine-tune/test_predictions.json"),"--frozen",str(r/"frozen/test_predictions.json"),"--output",str(r/"comparison")],cwd=repo,check=True)
for mode in ("fine-tune","frozen"):
    subprocess.run([sys.executable,"-m","experiments.week_3_4.demo","--device","cuda","--checkpoint",str(r/mode/"best.pt"),"--ids","small-00009","small-00010","--output",str(r/mode/"demo.json")],cwd=repo,check=True)
```

Tải kết quả và trọng số xuống trước khi kết thúc phiên. Lưu `best.pt` ngoài Git.

</details>

## Mã nguồn

| File | Chức năng |
|---|---|
| [audit.py](audit.py) | Kiểm tra trùng lặp, rò rỉ dữ liệu và cắt token |
| [run_kaggle.py](run_kaggle.py) | Điều phối huấn luyện và lưu log |
| [report.py](report.py) | Tính lại chỉ số từ dự đoán thực tế |
| [charts.py](charts.py) | Xuất biểu đồ ROC và ma trận nhầm lẫn |
| [demo.py](demo.py) | Suy luận bằng checkpoint đã huấn luyện |
| [verify_full_run.py](verify_full_run.py) | Kiểm chứng kết quả, xuất lịch sử epoch và mẫu sai đại diện |
| [verify_checkpoint_backup.py](verify_checkpoint_backup.py) | Kiểm tra ZIP, sao lưu và đối chiếu dự đoán CPU/GPU |
