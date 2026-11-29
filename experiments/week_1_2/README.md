# Hướng dẫn chạy thử APPT (tuần 1–2)

## Chạy lại trên Windows

Các lệnh PowerShell sau chạy từ thư mục gốc của repo. Môi trường dùng Python 3.10. Nếu Python 3.10 được cài ở vị trí khác, sửa `$apptPython310` trước khi tạo `.venv`. Máy đã có `.venv` có thể dùng trực tiếp các lệnh từ bước kiểm tra dữ liệu.

```powershell
$apptPython310 = "$env:LOCALAPPDATA/Programs/Python/Python310/python.exe"
if (!(Test-Path .venv/Scripts/python.exe)) { & $apptPython310 -m venv .venv }
.venv/Scripts/python.exe -m pip install --upgrade pip
.venv/Scripts/python.exe -m pip install torch==2.8.0+cpu --extra-index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python.exe -m pip install -r experiments/week_1_2/requirements.txt

.venv/Scripts/python.exe experiments/week_1_2/data.py
.venv/Scripts/python.exe -m unittest discover -s experiments/week_1_2 -p test_metrics.py
.venv/Scripts/python.exe -m experiments.week_1_2.baseline --output-dir experiments/week_1_2/results
.venv/Scripts/python.exe -m experiments.week_1_2.compare_results --output experiments/week_1_2/results/comparison_metrics.json
```

Lần chạy đầu cần truy cập Hugging Face để tải `google-bert/bert-base-uncased` ở revision `86b5e0934494bd15c9632b12f734a8a67f723594`. Nếu đã có snapshot của revision này ở máy, thêm `--encoder-local-dir <đường-dẫn>` vào mỗi lệnh chạy `pilot.py`. Mỗi lần chạy dùng một thư mục đầu ra rỗng.

```powershell
$apptRun = Join-Path 'experiments/week_1_2/runs' ('rerun-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
$apptEncoderArgs = @()
$apptEncoder = '.cache/appt/bert-base-uncased'
if (Test-Path "$apptEncoder/model.safetensors") { $apptEncoderArgs = @('--encoder-local-dir', $apptEncoder) }
.venv/Scripts/python.exe -u experiments/week_1_2/pilot.py --mode fine-tune --device cpu --max-length 64 --forward-only --output-dir "$apptRun/forward" @apptEncoderArgs
.venv/Scripts/python.exe -u experiments/week_1_2/pilot.py --mode fine-tune --device cpu --max-length 64 --epochs 1 --batch-size 16 --output-dir "$apptRun/fine-tune" @apptEncoderArgs
.venv/Scripts/python.exe -u experiments/week_1_2/pilot.py --mode frozen --device cpu --max-length 64 --epochs 1 --batch-size 16 --output-dir "$apptRun/frozen" @apptEncoderArgs
```

Trên máy có GPU NVIDIA, cài bản PyTorch CUDA tương ứng với driver rồi đổi `--device cpu` thành `--device cuda`. `summary.json` ghi thời gian từng giai đoạn và VRAM CUDA đỉnh theo MiB. Trường VRAM có giá trị `null` khi chạy trên CPU.

Trong cấu hình đóng băng, BERT không cập nhật trọng số và chạy ở chế độ `eval()` trong lúc huấn luyện LSTM và đầu phân loại. Pilot giữ nhãn gốc `1 = correct` và dùng validation riêng để chọn checkpoint. Khi đối chiếu với tài liệu gốc, kiểm tra cả quy ước nhãn và giao thức chia dữ liệu. [Mã huấn luyện upstream](https://github.com/iSEngLab/APPT/blob/7a254a223d1b999117ee6c204aca8089f6f88a75/code/train.py) · [Bài báo APPT](https://arxiv.org/abs/2301.12453)

## Dự đoán từ checkpoint

Sau khi chạy hai lệnh huấn luyện ở trên, giữ biến `$apptRun` trỏ tới thư mục lần chạy đó. CLI dùng `best.pt` do `pilot.py` tạo. Định dạng này chứa trọng số và tokenizer nên CLI có thể tải trực tiếp khi máy không truy cập mạng.

```powershell
$apptId = (Get-Content experiments/week_1_2/split.json -Raw | ConvertFrom-Json).splits.test[0]
.venv/Scripts/python.exe experiments/week_1_2/infer.py --checkpoint "$apptRun/fine-tune/best.pt" --id $apptId
.venv/Scripts/python.exe experiments/week_1_2/infer.py --checkpoint "$apptRun/frozen/best.pt" --id $apptId
```

CLI xuất xác nhận `checkpoint_loaded`, đường dẫn, epoch, ID, nhãn thật, nhãn dự đoán và điểm của hai lớp. `score_correct` là điểm sigmoid của lớp `correct`. Tại ngưỡng `0.5`, điểm `score_correct` từ ngưỡng trở lên cho nhãn `1` (correct), điểm thấp hơn cho nhãn `0` (overfitting). [Đối chiếu CLI với dự đoán test](results/inference_check.json)

> **Lưu ý:** Tài liệu tuần 1–2 ghi lại dữ liệu và giao thức chạy thử lịch sử. Xem [kết quả thực nghiệm chính thức 10 epoch](../week_3_4/RESULTS_20261129.md) và [hồ sơ nghiệm thu](../week_3_4/HANDOFF_20261129.md) cho trạng thái hiện tại.
