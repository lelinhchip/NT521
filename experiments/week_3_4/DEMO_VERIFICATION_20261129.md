# Kiểm chứng demo GPU — 29/11/2026

> Lưu trữ trước khi sửa Fine-tune. Dùng [bảng ngày 17/12](../finetune_fix/RESULTS_20261217.md) và [demo Streamlit](../../demo_streamlit/README.md) cho báo cáo hiện tại.

Lượt chạy: `appt-results-20261129-041839`; commit huấn luyện: `a5bfab83e4e103cc4500de7fce969ef453c680ce`.

Ảnh minh chứng do người dùng cung cấp cho thấy cell kiểm chứng Kaggle báo cả hai dòng `fine-tune DEMO VERIFIED` và `frozen DEMO VERIFIED`. Cell tải checkpoint `best.pt` của từng chế độ, dự đoán hai ID thuộc tập kiểm thử và đối chiếu nhãn dự đoán cũng như sai lệch tuyệt đối của xác suất (nhỏ hơn 1e-4) với `test_predictions.json`. Ảnh hiển thị thiết bị CUDA và checkpoint lần lượt ở epoch 1, 6.

| ID | Nhãn thật | Chế độ | Nhãn dự đoán | P(Correct) trong ảnh | P(Correct) đã lưu |
|---|---:|---|---:|---:|---:|
| small-00009 | 1 | fine-tune | 0 | 0.4545265734195709 | 0.4545265734195709 |
| small-00010 | 1 | fine-tune | 0 | 0.45445379614830017 | 0.4544537365436554 |
| small-00009 | 1 | frozen | 1 | 0.9101747274398804 | 0.9101747274398804 |
| small-00010 | 1 | frozen | 1 | 0.9641672372817993 | 0.9641671180725098 |

Các giá trị trong ảnh được chép lại thủ công, không phải dữ liệu JSON xuất trực tiếp. Các giá trị đã lưu lấy từ file dự đoán được kiểm chứng. Tất cả sai lệch nằm trong ngưỡng cho phép. Demo xác nhận tính nhất quán của dự đoán, không chứng minh mô hình luôn phân loại đúng. Cả hai mẫu có nhãn thật 1 (Correct).

## Minh chứng

- [Dự đoán Fine-tune](results/kaggle_20261129_041839/fine-tune/test_predictions.json).
- [Dự đoán Frozen](results/kaggle_20261129_041839/frozen/test_predictions.json).
- [Mã demo](demo.py) · [Notebook Kaggle](https://www.kaggle.com/code/katelynn1906/nt521/edit).

## Cập nhật sau khi sao lưu

Tại thời điểm kiểm chứng bằng ảnh, ZIP minh chứng chưa chứa trọng số. Sau đó, hai checkpoint và JSON demo đã được tải về Windows và kiểm chứng độc lập trên CPU (4 mẫu mỗi mô hình). Xem [JSON demo Fine-tune](results/kaggle_20261129_041839/fine-tune/demo.json), [JSON demo Frozen](results/kaggle_20261129_041839/frozen/demo.json) và [báo cáo kiểm chứng checkpoint](results/kaggle_20261129_041839/recomputed/checkpoint_verification.json). Không đưa trọng số lên GitHub.
