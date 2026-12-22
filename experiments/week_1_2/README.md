# Hướng dẫn chạy thử APPT (tuần 1–2)

> Tài liệu tuần 1–2. Xem [kết quả ngày 17/12](../finetune_fix/RESULTS_20261217.md) và [demo hiện tại](../../demo_streamlit/README.md).

[Dữ liệu và nhãn](DATA.md) · [Giao thức đánh giá](EVALUATION.md) · [Kiến trúc và log](MODEL.md) · [Kết quả GPU ngày 17/11](results/gpu_20261117)

## Chạy lại trên Windows

Mở PowerShell tại thư mục gốc. Dùng Python 3.10 và [cài môi trường demo](../../demo_streamlit/README.md) nếu chưa có `.venv`. Kiểm tra bộ chia và tính lại chỉ số từ dự đoán CPU đã lưu bằng các lệnh sau.

```powershell
.venv/Scripts/python.exe experiments/week_1_2/data.py
.venv/Scripts/python.exe -m unittest -v experiments.week_1_2.test_metrics
.venv/Scripts/python.exe -m experiments.week_1_2.compare_results
```

<details>
<summary>Chạy lại baseline và APPT một epoch</summary>

Lượt thử dùng `legacy_last` và F1 Overfitting. Các lệnh bên dưới chỉ định rõ hai tham số này vì giá trị mặc định đã đổi từ ngày 17/12.

Lần chạy đầu cần truy cập Hugging Face để tải `google-bert/bert-base-uncased` ở revision `86b5e0934494bd15c9632b12f734a8a67f723594`. Nếu đã có snapshot của revision này ở máy, thêm `--encoder-local-dir <đường-dẫn>` vào mỗi lệnh chạy `pilot.py`. Mỗi lần chạy dùng một thư mục đầu ra rỗng.

```powershell
$apptRun = Join-Path 'experiments/week_1_2/runs' ('rerun-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
.venv/Scripts/python.exe -m experiments.week_1_2.baseline --output-dir "$apptRun/baseline"
$apptEncoderArgs = @('--sequence-pooling', 'legacy_last', '--checkpoint-metric', 'overfitting-f1')
$apptEncoder = '.cache/appt/bert-base-uncased'
if (Test-Path "$apptEncoder/model.safetensors") { $apptEncoderArgs += @('--encoder-local-dir', $apptEncoder) }
.venv/Scripts/python.exe -u experiments/week_1_2/pilot.py --mode fine-tune --device cpu --max-length 64 --forward-only --output-dir "$apptRun/forward" @apptEncoderArgs
.venv/Scripts/python.exe -u experiments/week_1_2/pilot.py --mode fine-tune --device cpu --max-length 64 --epochs 1 --batch-size 16 --output-dir "$apptRun/fine-tune" @apptEncoderArgs
.venv/Scripts/python.exe -u experiments/week_1_2/pilot.py --mode frozen --device cpu --max-length 64 --epochs 1 --batch-size 16 --output-dir "$apptRun/frozen" @apptEncoderArgs
```

Trên máy có GPU NVIDIA, cài bản PyTorch CUDA tương ứng với driver rồi đổi `--device cpu` thành `--device cuda`. `summary.json` ghi thời gian từng giai đoạn và VRAM CUDA đỉnh theo MiB. Trường VRAM có giá trị `null` khi chạy trên CPU.

## Dự đoán từ checkpoint

Sau khi chạy hai lệnh huấn luyện ở trên, giữ biến `$apptRun` trỏ tới thư mục lần chạy đó. CLI dùng `best.pt` do `pilot.py` tạo. Định dạng này chứa trọng số và tokenizer nên CLI có thể tải trực tiếp khi máy không truy cập mạng.

```powershell
$apptId = (Get-Content experiments/week_1_2/split.json -Raw | ConvertFrom-Json).splits.test[0]
.venv/Scripts/python.exe experiments/week_1_2/infer.py --checkpoint "$apptRun/fine-tune/best.pt" --id $apptId
.venv/Scripts/python.exe experiments/week_1_2/infer.py --checkpoint "$apptRun/frozen/best.pt" --id $apptId
```

`score_correct` là điểm dự đoán Correct. Điểm từ 0,5 trở lên cho nhãn 1, điểm thấp hơn cho nhãn 0. [Đối chiếu dự đoán CLI](results/inference_check.json)

</details>
