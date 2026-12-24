# 152 lỗi chung trên Small và EDA Small – Large

[Trang chính](../../README.md) · [Báo cáo 12 trang](NT521_Phan_tich_152_loi_va_EDA.pdf) · [152 dự đoán sai chung](NT521_152.csv) · [Gói dữ liệu và mã kiểm chứng](NT521_Du_lieu_va_kiem_chung.zip) · [Streamlit](../../demo_streamlit/README.md)

**Cập nhật 24/12.** Trong 152 lỗi của ba cấu hình gốc, Fine-tune 1e-5 [sửa đúng 13 mẫu](../small_cv5/lr_20261224_e35a3b2c/NT521_Small_152_loi_sau_FineTune.csv). Còn 139 mẫu sai ở cả bốn cấu hình. Nếu thay Fine-tune 5e-5 bằng 1e-5 trong bộ ba, 37 mẫu khác cũng trở thành lỗi chung, nâng tổng lên 176. [Phân tích](../small_cv5/lr_20261224_e35a3b2c/README.md). Danh sách 152 mẫu, 12 ca Java và EDA dưới đây vẫn dùng kết quả 23/12.

## Bản vá nào bị cả ba mô hình đánh giá sai?

Mỗi ID có một dự đoán ngoài tập huấn luyện (OOF) cho từng mô hình. Đối chiếu [3.549 dự đoán](../small_cv5/kaggle_20261223/oof_predictions.csv) của TF-IDF, Frozen và Fine-tune theo ID, fold, nhóm và nhãn. Ngưỡng P(Correct) là 0,5. Overfitting là lớp dương.

| Nhãn gốc | Cả ba dự đoán | Cùng sai / số mẫu cùng nhãn | Tỷ lệ |
|---|---|---:|---:|
| Correct | Overfitting · FP | 94 / 535 | 17,57% |
| Overfitting | Correct · FN | 58 / 648 | 8,95% |
| Toàn bộ Small | | **152 / 1.183** | **12,85%** |

- 152 dòng thuộc 99 nhóm, với 151 cặp mã khác nhau. Có 62 mẫu chỉ thêm từ tố, 30 mẫu chỉ xóa và 60 mẫu vừa thêm vừa xóa.
- Chỉ 2 mẫu có ít nhất một vế vượt 512 token BERT. 28 mẫu có cặp đảo chiều nguyên văn trong Small. Ví dụ 00146 và 00457 đều mang nhãn Correct. Cần đối chiếu mã nguồn gốc trước khi cân nhắc đổi nhãn.
- Các mẫu dưới đây lấy từ **5-fold ngày 23/12**. [Phân tích 12 mẫu từ lần chia ngày 17/12](../finetune_fix/error_analysis/README.md) dùng kết quả khác.

## 12 mẫu chuyên sâu

Sáu cặp gồm 6 FN và 6 FP, thuộc 12 nhóm ở cả 5 fold. Nhóm chọn có chủ đích để thử các trường hợp biên. [Mã Java](Check12.java) và [22 kết quả](Check12.txt) mô phỏng phần thay đổi. PASS nghĩa là quan sát được hành vi dự kiến trong ví dụ rút gọn. Việc kết luận một bản vá đúng với toàn dự án còn cần đặc tả và bộ kiểm thử gốc.

| Tình huống | FN · Bỏ sót | FP · Báo nhầm |
|---|---|---|
| Vị trí cuối dòng | 00732 · Bỏ giới hạn chỉ số | 00453 · Cho phép vị trí cuối |
| Điều kiện biên | 00705 · ƯCLN với số 0 | 00007 · Khoảng rỗng |
| Kiểm tra nhãn | 00647 · So sánh mất đối xứng | 00146 · Điều kiện null đảo chiều |
| API và cấu hình | 00900 · Đổi nghĩa đối số | 00110 · Cờ bỏ qua xử lý |
| Chuỗi | 00930 · Bước nhảy UTF-16 | 00446 · Giới hạn lower |
| Tính toán | 01092 · Mất phần thập phân | 00533 · Bỏ qua cặp thiếu dữ liệu |

Trong **Kết quả nghiên cứu → 152 lỗi chung**, chọn **12 mẫu chuyên sâu** để xem đầu vào, đầu ra, diễn giải và điểm của từng mô hình. Bản PDF trình bày theo cặp ở trang 6–11.

## EDA Small – Large

| Thống kê trên toàn bộ dữ liệu | Small | Large công khai |
|---|---:|---:|
| Tổng số mẫu | 1.183 | 9.939 |
| Overfitting / Correct | 648 / 535 | 4.821 / 5.118 |
| Trung vị token trước → sau | 86 → 85 | 157 → 137 |
| Có ít nhất một vế trên 512 token | 17 | 992 |
| Mã trước và sau giống nhau | 1 | 1.027 |
| Tỷ lệ mã ngắn đi trong lớp Overfitting | 32,25% | 90,40% |
| Tỷ lệ mã ngắn đi trong lớp Correct | 59,07% | 22,18% |

**Đối chứng theo độ dài.** Tính số ký tự gồm cả khoảng trắng. Trong mỗi tập train, tách hai nhóm theo việc mã sau có ngắn hơn hay không, rồi dự đoán nhãn đa số của từng nhóm trên test. Khi mã ngắn đi, cả năm fold Small đều chọn Correct, còn Large chọn Overfitting.

| Đánh giá | Quy tắc độ dài | TF-IDF + LR | TF-IDF đúng khi quy tắc sai |
|---|---:|---:|---:|
| Small · gộp 1.183 mẫu test của 5 fold | 63,82% | 69,40% | 248 / 428 |
| Large · 1.491 mẫu test cố định | 83,23% | 92,89% | 215 / 250 |

Ở Small, 118/428 mẫu trái quy tắc bị cả ba mô hình dự đoán sai (27,57%), so với 34/755 ở nhóm còn lại (4,50%). Đây là liên hệ thống kê, chưa chứng minh mô hình dựa vào độ dài.

[Large công khai](../large/README.md) có 9.939 mẫu, khác quy mô 49.694 trong Bảng 2 của bài báo. Giữ đủ 1.491 mẫu test cho kết quả chính. Sau khi chốt mô hình bằng validation, xem riêng 250 mẫu trái quy tắc, 125 mẫu vượt 512 token và 141 mẫu có hai vế giống nhau. Các tập con có thể giao nhau.

### Đối chiếu sau khi có kết quả Large

Trên 250 mẫu trái quy tắc, Frozen đúng 235 và Fine-tune đúng 234. Hai mô hình lần lượt bỏ sót 7 và 15 mẫu. Trên 125 mẫu vượt 512 token, Frozen đúng 125, Fine-tune đúng 119. [Xem toàn bộ nhóm và ba lỗi chung của Large](../large/results/kaggle_20261223_4c78709c/README.md). Gói EDA và PDF trên trang này giữ nguyên dữ liệu ban đầu.

## Kiểm chứng trên CPU

Tải và giải nén [gói kiểm chứng](NT521_Du_lieu_va_kiem_chung.zip) vào thư mục riêng. Mở `NT521_152.html` để tra cứu ngoại tuyến. Gói có đặc trưng theo ID, dự đoán, bộ chia, danh sách test Large và hướng dẫn tính lại từ dữ liệu gốc. Tại thư mục giải nén, dùng Python 3.11 trở lên và JDK 21.

```shell
python -m pip install numpy pandas scikit-learn
python verify.py
python stats.py
python features.py
java Check12.java
```

Các lệnh tạo lại bảng phân tích trong thư mục giải nén. Demo đọc các tệp đã lưu và không cần chạy lại mô hình. Nguồn đối chiếu là [phiên bản cb63a1e](https://github.com/lelinhchip/NT521/tree/cb63a1ef53355387e8c52eb9e8cb76bd61e6a32a).
