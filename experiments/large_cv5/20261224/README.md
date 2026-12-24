# NT521 · Large Public 5-fold, 24/12/2026

Nhóm 03 so sánh bốn cấu hình trên cùng năm bộ chia của 9.939 mẫu Large Public, với 4.821 mẫu Overfitting và 5.118 mẫu Correct. Mỗi mẫu làm test một lần trong mỗi cấu hình. Bản vá có P(Correct) dưới 0,5 được dự đoán là Overfitting (lớp dương 0). Nhóm không thay thế kết quả của lần chia cố định ngày 23/12.

| Cấu hình | Accuracy (%) | F1 Overfitting (%) | ROC-AUC (%) | Bỏ sót | Báo nhầm |
|---|---:|---:|---:|---:|---:|
| TF-IDF + LR | 93,02 ± 1,18 | 93,12 ± 1,12 | 98,45 ± 0,22 | 125 | 569 |
| Frozen | 98,42 ± 0,12 | 98,36 ± 0,12 | 99,80 ± 0,07 | 100 | 57 |
| Fine-tune 5e-5 | 97,24 ± 0,85 | 97,13 ± 0,94 | 99,46 ± 0,28 | 166 | 108 |
| Fine-tune 1e-5 | **98,90 ± 0,07** | **98,87 ± 0,08** | **99,88 ± 0,07** | **61** | **48** |

Các tỷ lệ là trung bình ± độ lệch chuẩn mẫu của năm fold. Hai cột lỗi là số đếm gộp. Không dùng ROC-AUC gộp 99,69% thay cho ROC-AUC trung bình 99,88% trong bảng chính.

## Kết quả và bàn luận

Fine-tune 1e-5 đứng đầu cả bốn cấu hình về Accuracy, F1 Overfitting và ROC-AUC trung bình. Khi giữ mức 5e-5 cho BiLSTM và FC rồi giảm riêng tốc độ học BERT từ 5e-5 xuống 1e-5, Accuracy tăng ở cả năm fold, trung bình tăng 1,66 điểm phần trăm. Có 209 mẫu chuyển từ sai sang đúng và 44 mẫu chuyển từ đúng sang sai, tương ứng thêm 165 mẫu phân loại đúng. So với Frozen, bản 1e-5 dự đoán đúng thêm 48 mẫu và tăng 0,48 điểm phần trăm Accuracy trung bình.

Trong 109 lần dự đoán sai của Fine-tune 1e-5, có 99 lần mô hình cho lớp đã chọn điểm từ 0,90 trở lên. Cả bốn cấu hình cùng sai ở 34 mẫu, gồm 19 lần bỏ sót và 15 lần báo nhầm. Điểm cao vẫn cần được đối chiếu với hành vi chương trình. Có 1.027 mẫu mà hai vế giống hệt nhau. Trong 1.598 mẫu trái với quy tắc “ngắn đi thì dự đoán Overfitting”, mô hình 1e-5 đoán đúng 1.546 mẫu.

Nguồn công khai mà nhóm sử dụng có 9.939 dòng, trong đó có 9.629 cặp mã khác nhau trước khi chuẩn hóa khoảng trắng. Không có đoạn mã trùng sau chuẩn hóa giữa train, validation, test trong từng fold. Điều đó chưa loại trừ các đoạn mã gần giống, chênh lệch định dạng và khác biệt về nguồn dữ liệu. Kết quả giới hạn trên tập mà nhóm truy cập được. Bảng II của bài báo APPT ghi 49.694 mẫu. Kết quả bài báo chỉ để tham khảo, chưa thể kết luận về dự án chưa thấy hoặc tính tương đương với toàn bộ tập của tác giả.

## Kiểm tra lại

Tại thư mục này, dùng Python 3.10 trở lên chạy lệnh sau với hai ZIP gốc và dữ liệu trong repo.

    python verify.py <ZIP_AB> <ZIP_1e-5> ../../../dataset/Large/data_code_large.pkl

Có thể bỏ đối số cuối nếu chỉ cần đối chiếu hai ZIP. Khi đó việc kiểm tra trùng mã và quy tắc độ dài sẽ được bỏ qua. Script dùng thư viện chuẩn, không tải BERT hay chạy mã trong ZIP. Script xác minh các tệp kết quả chính, bộ chia, nhãn, lựa chọn epoch và tính lại chỉ số. Tệp tiến độ tạm của A/B và best.pt không nằm trong bản xuất để đối chiếu. Lịch sử ghi nhận một số bước bị bỏ qua khi huấn luyện với AMP. Cả 15 lượt mạng đều có đủ 10 epoch và dự đoán test.

- mean_sd.csv và slide_19.csv chứa kết quả công bố. Tệp slide_14.csv của notebook gốc tương ứng trang 19 trên Canva.
- metrics_by_fold.csv bổ sung epoch 1e-5 còn thiếu từ ZIP riêng, lần lượt 10, 1, 6, 7, 2. history.csv ghép đủ 150 dòng.
- pooled_metrics.csv chứa chỉ số trên toàn bộ 9.939 mẫu. splits.csv và fold_1.json đến fold_5.json lưu dấu vết chia dữ liệu.
- predictions_by_id.csv chứa một dòng mỗi ID. Các cột score là P(Correct). fixed và regressed chỉ kết quả thay đổi giữa 5e-5 và 1e-5.
- oof_predictions.csv có 39.756 dự đoán. common_errors.csv có 34 mẫu. verification.json chứa kết quả kiểm tra độc lập.
- paper_comparison.csv giữ số liệu cũ và thêm bốn dòng NT521 CV5. Bảng gốc của Small không đổi.

Nguồn gồm hai ZIP của nhóm, [repo NT521](https://github.com/lelinhchip/NT521/tree/a2fc7ed5c2c076280de6f00ed30c5412e57682f6) và [Zhang và cộng sự, IEEE TSE 2024](https://doi.org/10.1109/TSE.2024.3354969).
