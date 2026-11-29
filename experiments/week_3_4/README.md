# APPT — Hướng dẫn và bàn giao tuần 3–4

Đã hoàn thành thực nghiệm chính thức và nghiệm thu checkpoint ngày 29/11/2026. Xem [kết quả chính thức](RESULTS_20261129.md) và [hồ sơ bàn giao](HANDOFF_20261129.md) trước khi chạy lại.

## 1. Các công việc đã kiểm chứng

- [Kiểm tra dữ liệu](results/data_audit.json): 1.183 bản vá, 6 dòng trùng nguyên bản, 13 dòng trùng sau chuẩn hóa khoảng trắng; không có đoạn mã chuẩn hóa giao nhau giữa ba tập. Chưa loại trừ được rò rỉ dữ liệu ở cấp bug hoặc dự án.
- Số cặp bị cắt ít nhất một vế ở giới hạn 64/128/256/512 token lần lượt là 944/310/86/17.
- Lượt chạy thử (pilot) một epoch: [bảng kết quả](results/pilot_gpu_verified/comparison.csv), [mẫu sai](results/pilot_gpu_verified/error_cases.csv), [ma trận nhầm lẫn](results/pilot_gpu_verified/confusion.vi.svg), [ROC](results/pilot_gpu_verified/roc.vi.svg). Baseline chạy CPU; hai phiên bản APPT dùng kết quả Tesla T4 trước đó.
- [Demo CPU pilot](results/demo_cpu_pilot.json) thuộc checkpoint fine-tune CPU một epoch, không phải kết quả chính thức.
- Môi trường Kaggle: Python 3.13.16, PyTorch 2.11.0+cu130, Transformers 4.55.4, NumPy 2.1.3, Tokenizers 0.21.4; hai GPU Tesla T4. Lượt kiểm tra nhỏ với 16 mẫu huấn luyện, 8 xác thực và 8 kiểm thử, 512 token, batch 4, một epoch đã thành công.
- Lượt chính thức: cả Fine-tune và Frozen chạy đủ 10 epoch, checkpoint lần lượt ở epoch 1 và 6. [Bảng kết quả chính thức](results/kaggle_20261129_041839/recomputed/comparison.csv).
- Hai checkpoint đã được tải về máy Windows, sao lưu ngoài Git và kiểm chứng độc lập trên CPU. [Minh chứng](results/kaggle_20261129_041839/recomputed/checkpoint_verification.json).

## 2. Huấn luyện lại trên Kaggle (chỉ khi cần)

Không cần huấn luyện lại để sử dụng checkpoint đã lưu. Nếu muốn tái lập, bật GPU, Internet và dùng môi trường Python có sẵn trên Kaggle (không cài NumPy 1.26.4 cho Python 3.13). Sau khi xác minh CUDA và repository đã clone, chạy:

```python
import sys, subprocess
from datetime import datetime
from pathlib import Path
repo = Path("/kaggle/working/NT521-w34")
run_dir = "/kaggle/working/appt-results-" + datetime.now().strftime("%Y%m%d-%H%M%S")
subprocess.run([sys.executable,"-u","-m","experiments.week_3_4.run_kaggle","--output",run_dir,"--epochs","10","--batch-size","4","--max-length","512"],cwd=repo,check=True)
```

Không ghi đè thư mục lượt chạy cũ. Nếu thiếu VRAM (OOM), ghi nhận lỗi, giảm batch size cho cả hai phiên bản và chạy trong thư mục mới. Chương trình chọn checkpoint dựa vào F1 trên tập xác thực, sau đó BCE thấp hơn và epoch sớm hơn; không chọn theo tập kiểm thử. Mỗi lượt sử dụng một GPU. Đây là một bộ chia theo nhóm, không phải giao thức 5-fold của bài báo.

## 3. Xuất biểu đồ và demo sau khi huấn luyện

```python
from pathlib import Path
r = Path(run_dir)
subprocess.run([sys.executable,"-m","experiments.week_3_4.charts","--metrics",str(r/"comparison/metrics.json"),"--baseline",str(r/"baseline/baseline_predictions.csv"),"--fine",str(r/"fine-tune/test_predictions.json"),"--frozen",str(r/"frozen/test_predictions.json"),"--output",str(r/"comparison")],cwd=repo,check=True)
for mode in ("fine-tune","frozen"):
    subprocess.run([sys.executable,"-m","experiments.week_3_4.demo","--device","cuda","--checkpoint",str(r/mode/"best.pt"),"--ids","small-00009","small-00010","--output",str(r/mode/"demo.json")],cwd=repo,check=True)
```

Nếu bản clone Kaggle chưa có `charts.py` hoặc `demo.py`, cập nhật nhánh đang sạch bằng `git pull --ff-only` trước khi chạy. Tải kết quả và trọng số xuống trước khi kết thúc phiên Kaggle. Không đưa file trọng số dung lượng lớn lên GitHub; chỉ commit các chỉ số, log, dự đoán, cấu hình và minh chứng.

## 4. Chạy demo checkpoint chính thức trên Windows

Trên máy đã được nghiệm thu, dùng môi trường Python có sẵn và checkpoint sao lưu:

```powershell
Set-Location F:/NT521-w3-w4
& F:/APPT/.venv/Scripts/python.exe -m experiments.week_3_4.demo --checkpoint F:/APPT-checkpoint-backups/kaggle_20261129_041839/frozen/best.pt --ids small-00009 small-00010 small-00536 small-00538
```

Thay `frozen` bằng `fine-tune` để chạy phiên bản còn lại. Các thành viên khác cần thay đường dẫn repository, môi trường Python và bản sao checkpoint tương ứng trên máy mình. Bỏ `--ids` để nhập ID tương tác. Chỉ tải checkpoint đáng tin cậy.

Nhãn 0 = Overfitting; nhãn 1 = Correct. Điểm dự đoán là P(Correct), không phải chứng minh hình thức tính đúng đắn của bản vá. Demo kiểm chứng sự nhất quán của dự đoán, không đồng nghĩa mô hình đạt độ chính xác 100%.

## 5. Các file mã nguồn quan trọng

| File | Chức năng |
|---|---|
| [audit.py](audit.py) | Kiểm tra trùng lặp, rò rỉ dữ liệu và cắt token |
| [run_kaggle.py](run_kaggle.py) | Điều phối huấn luyện và lưu log |
| [report.py](report.py) | Tính lại chỉ số từ dự đoán thực tế |
| [charts.py](charts.py) | Xuất biểu đồ ROC và ma trận nhầm lẫn |
| [demo.py](demo.py) | Suy luận bằng checkpoint đã huấn luyện |
| [verify_full_run.py](verify_full_run.py) | Kiểm chứng kết quả, xuất lịch sử epoch và mẫu sai đại diện |
| [verify_checkpoint_backup.py](verify_checkpoint_backup.py) | Kiểm tra ZIP, sao lưu và đối chiếu dự đoán CPU/GPU |

Xem [hồ sơ nghiệm thu cuối](HANDOFF_20261129.md) để biết vị trí sao lưu và giới hạn nghiên cứu.

> Biểu đồ tiếng Việt là bản trình bày từ SVG gốc, chỉ dịch nhãn hiển thị (Sai = Overfitting, Đúng = Correct); dữ liệu, hình học và kết quả gốc không đổi.
