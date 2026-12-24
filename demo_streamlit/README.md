# Demo APPT trên Streamlit

[Trang chính](../README.md) · [Kết quả 5-fold](../experiments/small_cv5/README.md) · [Kết quả ngày 17/12](../experiments/finetune_fix/RESULTS_20261217.md)

Mở [Run_APPT.cmd](../Run_APPT.cmd) ở thư mục gốc. Trình duyệt sẽ mở [http://127.0.0.1:8521](http://127.0.0.1:8521). Giữ cửa sổ lệnh mở khi trình bày và nhấn Ctrl+C để dừng.

## Cài trên Windows

Nếu máy đã có môi trường demo, chuyển đến [kịch bản](#kịch-bản-demo). Trên máy mới, mở PowerShell tại thư mục gốc của repo.

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r demo_streamlit/requirements.txt
```

- **Xem kết quả** bằng cách chạy `.\Run_APPT.cmd` và chọn **Kết quả nghiên cứu**. Xem kết quả đã lưu không cần tải checkpoint.
- **Dự đoán trực tiếp** cần `fine-tune/best.pt` và `frozen/best.pt` để so sánh. Lấy thư mục `full` từ đầu ra [Kaggle phiên bản 2](https://www.kaggle.com/code/katelynn1906/fine-tune-fix?scriptVersionId=384042151) nếu có quyền hoặc dùng bản sao của nhóm. Ứng dụng kiểm tra [SHA-256](../experiments/finetune_fix/results/kaggle_20261217_074726_791595/checkpoint_backup.json) trước khi nạp từng tệp.

```powershell
# Thay đường dẫn bên dưới bằng thư mục chứa fine-tune và frozen.
$env:APPT_CHECKPOINT_DIR = 'D:\APPT\full'
.\Run_APPT.cmd
```

Trình khởi động ưu tiên `APPT_DEMO_PYTHON`, sau đó tìm `.venv` trong repo và cuối cùng dùng môi trường có sẵn trên máy demo. Khi đổi đường dẫn, dừng máy chủ cũ và chạy lại trong cùng cửa sổ PowerShell.

## Duyệt bản vá

1. Chọn **Small** (1.183 bản vá) hoặc **Large** (9.939 bản vá). Gõ ID vào ô **Chọn bản vá**. Thử `small-00750` để xem một ca chỉ Fine-tune 1e-5 dự đoán đúng hoặc `large-00041` để xem một ca cả bốn cùng sai.
2. Giữ **So sánh 4 mô hình** hoặc chọn riêng TF-IDF + LR, Frozen, Fine-tune 5e-5 hay Fine-tune 1e-5. Mỗi thẻ hiển thị điểm P(Correct) đã lưu từ fold kiểm thử của ID này. Điểm dưới 0,5 tương ứng với Overfitting. Ứng dụng xét điểm trước khi làm tròn.
3. Bật **Mở nhãn thật** để đối chiếu. Bỏ sót là dự đoán Correct cho bản vá Overfitting. Báo nhầm là trường hợp ngược lại. Khi đổi ID, nhãn được ẩn lại.
4. **Sửa bản sao** đưa hai đoạn gốc vào **Nhập mã Java**. Bấm **Phân tích** để chạy trên CPU với checkpoint Small ngày 17/12. Điểm 5-fold và nhãn thật chỉ áp dụng cho bản gốc.

[Small](../experiments/small_cv5/lr_20261224_e35a3b2c/oof_predictions.csv) và [Large](../experiments/large_cv5/20261224/oof_predictions.csv) có tổng cộng 44.488 dự đoán. Không cần checkpoint để tra cứu. Ứng dụng kiểm tra ID, fold, nhãn, ngưỡng và đủ bốn dự đoán trên mỗi mẫu trước khi hiển thị.

## Kết quả nghiên cứu

- **Small · 5-fold** hiển thị trung bình ± độ lệch chuẩn, biểu đồ từng fold và số lỗi gộp trên 1.183 mẫu. Chọn chỉ số, mở phần tra cứu để lọc theo mô hình, fold, loại lỗi hoặc ID. Có thể tải 4.732 dự đoán hoặc 3.549 dòng của ba cấu hình gốc.
- **Large · 5-fold** hiển thị bốn cấu hình trên 9.939 mẫu. Có thể lọc theo ID, fold, loại lỗi và tải dự đoán.
- **Learning rate** đối chiếu BERT 1e-5 với 5e-5. Chọn Accuracy, Recall hoặc F1 để xem từng fold. Đổi sang BCE validation để giải thích rủi ro quá khớp và xem bảng độ tin cậy. [Báo cáo và mã kiểm tra](../experiments/small_cv5/lr_20261224_e35a3b2c/README.md).
- **152 lỗi chung** cho phép lọc theo fold, hướng sai, kiểu sửa, đặc điểm và ID. Chọn **12 mẫu chuyên sâu** hoặc tìm `00732` rồi `00453` để đối chiếu hai cách xử lý vị trí cuối dòng. Mở mã gốc và xem kết quả kiểm thử Java rút gọn ngay dưới điểm của bốn cấu hình. Chọn **1e-5 sửa đúng** để xem 13 mẫu, hoặc **1e-5 vẫn sai** để xem 139 mẫu.
- Trong **EDA và đối chiếu**, chọn **EDA Small – Large** để so sánh số mẫu, nhãn, token và tỷ lệ mã ngắn đi. Đổi đại lượng trên biểu đồ. Đổi Accuracy, F1, Recall, FN hoặc FP để xem ba mô hình trên cùng nhóm. Tải bảng đủ 1.491 ID hoặc 250 mẫu trái quy tắc. Các tệp EDA cũ vẫn có ở cuối trang. [Phương pháp và dữ liệu](../experiments/error_analysis_cv5/README.md).
- **Đối chiếu** cho phép chuyển giữa Small và Large trong Bảng VII của APPT, tải CSV, giữ bảng 177 mẫu và 5-fold, đồng thời thêm bảng Small gộp 5 fold và Large test. Các bộ chia khác nhau nên không dùng chênh lệch này làm mức tăng chất lượng.

### Lịch sử thực nghiệm

Mở mục này để xem hai bộ kết quả chia tập cố định.

- **177 mẫu · 17/12** giữ bảng điểm cũ, ma trận nhầm lẫn, ROC và bộ lọc dự đoán.
- **Large · 23/12** hiển thị bảng test và validation, lịch sử chọn checkpoint, ma trận và dự đoán theo ID. Mở ba ca sai chung hoặc lọc FN, FP của từng mô hình. Chọn **Tất cả** trước khi tra cứu ID ngoài ba ca mặc định. [Báo cáo Large](../experiments/large/results/kaggle_20261223_4c78709c/README.md).

## Kịch bản demo

Chọn **Small · CPU trực tiếp** để dùng bộ 177 mẫu test và checkpoint ngày 17/12 trong kịch bản dưới đây. Cùng một ID có thể có điểm 5-fold khác vì mô hình đã học trên tập train khác.

| Mẫu | Thao tác | Điểm cần giải thích |
|---|---|---|
| A · small-00453 | Chọn **So sánh hai mô hình**, bấm **Phân tích**, rồi mở nhãn thật. | Fine-tune cho 0,5432, Frozen cho 0,0012. Nhãn thật là Correct. |
| B · small-00809 | Chọn **Fine-tune**, bấm **Phân tích**, bật **Thử điều kiện biên** rồi tắt `line`. | Điểm 0,4382. B vẫn vào nhánh vì `p == n` đúng. Đây là phép thử do người trình bày thiết kế. |
| B · Bên trong mô hình | Xem token, mask, BERT, BiLSTM và sigmoid. | BiLSTM nhận 122 vị trí × 1.536 đặc trưng. Lớp tuyến tính nhận 512 đặc trưng. |
| C · small-01009 | Bấm **Phân tích** và mở nhãn thật. | Fine-tune cho 0,8722 nhưng nhãn là Overfitting. Điểm cao vẫn có thể sai. |

Có thể chọn bất kỳ ID test nào hoặc nhập hai đoạn Java. Ứng dụng xử lý mã như văn bản. Nếu một vế dài hơn 512 token, mô hình giữ 256 token đầu và 256 token cuối.

## Kiểm tra

Dùng Python của môi trường demo từ thư mục gốc. Chạy `python demo_streamlit/test_review.py` để kiểm tra chọn mẫu, nhãn và bốn cấu hình. Chạy `python demo_streamlit/test_large_cv5.py` và `python demo_streamlit/test_error_views.py` để kiểm tra các mục nghiên cứu và chuyển lại kết quả cũ mà không cần checkpoint. Bài kiểm tra CPU so sánh 5 mẫu cho mỗi mô hình với Kaggle, sai số cho phép là 0,0001. Bài kiểm tra giao diện cần máy chủ đang chạy và Microsoft Edge.

```powershell
.\.venv\Scripts\python.exe demo_streamlit/verify_demo.py
.\.venv\Scripts\python.exe -m pip install playwright==1.55.0
.\.venv\Scripts\python.exe demo_streamlit/verify_ui.py
```

Ảnh kiểm tra được lưu trong `experiments/finetune_fix/local_runs/tv1_ui` và được loại khỏi Git.
