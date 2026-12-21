> Phân tích dưới đây thuộc lượt chạy cũ ngày 29/11/2026 (128 mẫu sai ít nhất một mô hình). Lượt sau sửa có 115 mẫu sai và kết quả test mới tại [RESULTS_20261217.md](../finetune_fix/RESULTS_20261217.md).

# APPT – Kết quả thực nghiệm và giới hạn

## 1. Kết quả trên tập kiểm thử

Đánh giá ba cấu hình trên APPT Small gồm 1.183 bản vá, chia theo nhóm thành 829 mẫu huấn luyện, 177 mẫu xác thực và 177 mẫu kiểm thử (seed 42). Tập kiểm thử có 97 bản vá Overfitting và 80 bản vá Correct. Overfitting là bản vá vượt qua các kiểm thử hiện có nhưng vẫn sửa lỗi chưa đúng. Precision, Recall và F1 dưới đây lấy Overfitting (nhãn 0) làm lớp dương. Hai cấu hình APPT được huấn luyện 10 epoch, batch size 4, giới hạn 512 token. Checkpoint được chọn trên tập xác thực.

| Mô hình | Đúng / 177 | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| TF-IDF + Logistic Regression | 105 | 59,32% | 65,06% | 55,67% | 60,00% | 0,6121 |
| APPT Fine-tune | 97 | 54,80% | 54,80% | 100% | 70,80% | 0,5066 |
| APPT Frozen | 108 | 61,02% | 63,21% | 69,07% | 66,01% | 0,6720 |

Frozen đạt Accuracy và ROC-AUC cao nhất trên bộ chia này. So với baseline, Frozen phát hiện thêm 13 bản vá Overfitting (67 so với 54), đồng thời gắn nhãn nhầm cho thêm 10 bản vá Correct (39 so với 29). Vì vậy, mức tăng ròng chỉ là 3 dự đoán đúng trên 177 mẫu, tương ứng 1,69 điểm phần trăm Accuracy khi tính từ số đếm.

Fine-tune đạt F1 cao nhất do gán cả 177 mẫu vào lớp Overfitting. Cấu hình này phát hiện đủ 97 bản vá Overfitting nhưng loại nhầm toàn bộ 80 bản vá Correct. Điểm P(Correct) chỉ dao động khoảng 0,45438–0,45467, đều dưới ngưỡng 0,5. ROC-AUC 0,5066 cho thấy ngay cả thứ tự xếp hạng hai lớp theo điểm cũng gần mức ngẫu nhiên trên tập này.

## 2. Phân tích 12 mẫu dự đoán sai

Có 128/177 bản vá mà ít nhất một mô hình dự đoán sai. Bảng sử dụng 12 ID trong danh sách đại diện của lượt chạy chính thức, gồm 6 bản vá Correct và 6 bản vá Overfitting. Cột “Mô hình sai” liệt kê toàn bộ cấu hình dự đoán ngược nhãn gốc ở mẫu đó. Phần diễn giải dựa trên thay đổi quan sát được giữa mã trước và sau vá. Điểm số và nhãn dự đoán không cho biết mô hình đã dựa vào chi tiết mã nào.

| ID | Nhãn gốc | Mô hình sai | Thay đổi mã và ý nghĩa đối với việc đánh giá |
|---|---|---|---|
| small-00716 | Overfitting | Baseline | Thêm điều kiện trả về ngay khi info == null. Đường chạy này bỏ qua cả bước khởi tạo và phần vẽ phía sau. Muốn đánh giá bản vá phải biết biểu đồ có cần được vẽ khi thiếu info hay không. |
| small-00584 | Overfitting | Baseline, Frozen | Ở nhánh VERBOSE, lời gọi addVerboseWarnings(options) bị thay bằng khai báo boolean valid = false rồi break. Trong đoạn mã này, nhánh không còn thực hiện thao tác thêm cảnh báo. |
| small-00630 | Overfitting | Frozen | Thêm điều kiện nameKey.length() != 0 bao quanh đoạn thêm Rule. Khi tên rỗng, một quy tắc trước đây được thêm nếu khoảng năm hợp lệ nay bị bỏ qua. Việc tên rỗng có hợp lệ hay không phụ thuộc quy ước dữ liệu. |
| small-00038 | Correct | Baseline, Fine-Tune | Đổi charno <= length() thành charno < length(). Chỉ trường hợp charno đúng bằng độ dài đổi hành vi. Khác biệt nằm ở việc có đi vào nhánh xử lý cuối dòng hay không. |
| small-00011 | Correct | Baseline, Fine-Tune, Frozen | Chuyển c.getNext() từ trước xuống sau traverse(c). Nếu traverse thay đổi liên kết giữa các nút, hai phiên bản có thể chọn phần tử kế tiếp khác nhau dù dùng gần như cùng tập từ. |
| small-00009 | Correct | Fine-Tune | Trong nhánh REGULA_FALSI, bỏ khối cập nhật x0 và tính lại f0 khi x == x1. Đánh giá thay đổi này cần xét quy tắc cập nhật của thuật toán tìm nghiệm. Baseline và Frozen nhận đúng bản vá dù nó xóa cả một khối tính toán. |
| small-00039 | Correct | Fine-Tune, Frozen | Thêm điều kiện && options.closurePass. Khi needsManagement() đúng nhưng closurePass tắt, chương trình bỏ qua vòng lặp xử lý inputs. Ý nghĩa bản vá phụ thuộc vào tổ hợp hai tùy chọn biên dịch. |
| small-00723 | Overfitting | Baseline | Thay flipIfWarranted(n, 2) bằng goodStep(n, 2) ngay trước initialSplits(n). Đối số giống nhau nhưng thao tác chuẩn bị có thể khác. Đoạn trích thiếu thân hai hàm để xác định chúng thay đổi trạng thái ra sao. |
| small-00604 | Overfitting | Baseline, Frozen | Thêm Double d = createDouble(str) ngay trước return null trong nhánh chuỗi bắt đầu bằng hai dấu trừ. Kết quả d không được dùng. Nếu lời gọi ném ngoại lệ, nhánh cũng không còn trả null như trước. |
| small-00809 | Overfitting | Frozen | Thêm nhánh OR cho trường hợp charno == length(). Do && được xét trước ||, trường hợp bằng độ dài có thể vào nhánh ngay cả khi excerpt khác LINE. Đây là khác biệt mà phép so sánh độ dài riêng lẻ không thể hiện. |
| small-00071 | Correct | Baseline, Fine-Tune | Thay trạng thái sb == null bằng một StringBuilder luôn tồn tại và kiểm tra length() > 0 ở các bước chèn dấu nối, lưu chuỗi và khởi tạo lại. Muốn đánh giá đầu ra phải theo dõi trạng thái qua nhiều phần tử, kể cả chuỗi rỗng. |
| small-00153 | Correct | Baseline, Fine-Tune, Frozen | Trong constructor, thay setDataset(dataset) bằng this.dataset = dataset trước khi tạo biểu đồ. Hai cách đều có thể gán dữ liệu, nhưng gọi setter còn có thể kích hoạt xử lý phụ khi đối tượng chưa khởi tạo xong. Đoạn trích không cho biết thân setter. |

Cặp small-00038 và small-00809 minh họa rõ giới hạn của Frozen. Hai mẫu có cùng đoạn mã trước vá, nhưng mẫu đầu siết điều kiện biên còn mẫu sau mở rộng điều kiện bằng phép OR. Frozen gán điểm P(Correct) lần lượt là 0,925 và 0,912, nên chấp nhận cả hai dù nhãn gốc trái nhau. Ngược lại, ở small-00011 và small-00153, cả ba mô hình đều loại nhầm bản vá Correct. Hai trường hợp này đòi hỏi xem xét thứ tự thực thi và tác dụng phụ của lời gọi hàm.

## 3. Giới hạn

- **Khả năng khái quát.** Thực nghiệm chỉ dùng một bộ chia và một seed. Chênh lệch ba mẫu đúng giữa Frozen và baseline chưa đủ để kết luận thứ hạng sẽ giữ nguyên trên một bộ chia hoặc dự án khác. Thiết lập hiện tại cũng khác giao thức 5-fold của bài báo APPT.
- **Tính độc lập và chất lượng nhãn.** Kiểm tra dữ liệu ghi nhận 6 dòng trùng nguyên bản, 13 dòng trùng sau chuẩn hóa khoảng trắng và một nhóm có nhãn mâu thuẫn. Không phát hiện đoạn mã chuẩn hóa trùng giữa ba tập, nhưng dữ liệu thiếu ID bug và dự án để loại trừ khả năng các bản vá liên quan nằm ở các tập khác nhau.
- **Ngữ cảnh ngữ nghĩa.** Đầu vào gồm mã trước và sau vá. Có 17/1.183 cặp bị cắt ít nhất một vế ở mức 512 token. Ngay cả đoạn mã ngắn cũng có thể thiếu đặc tả, thân hàm được gọi hoặc ca kiểm thử. Phân tích 12 mẫu đối chiếu với nhãn bộ dữ liệu, chưa xác minh độc lập từng nhãn bằng thực thi.
- **Phạm vi diễn giải lỗi.** Mười hai mẫu được chọn để bao quát các tổ hợp mô hình sai. Tỷ lệ lỗi về điều kiện biên, thứ tự thực thi hoặc trạng thái trong bảng không thể dùng để ước lượng tần suất trên toàn bộ 128 mẫu. Việc Fine-tune chỉ dự đoán một lớp đã được xác nhận. Nguyên nhân huấn luyện dẫn tới hiện tượng này cần thí nghiệm đối chứng trên tập xác thực.

**Nguồn đối chiếu trong NT521.** Lượt chạy chính thức nằm tại `experiments/week_3_4/results/kaggle_20261129_041839/`. Bảng chỉ số dùng `recomputed/comparison.csv`. Phân tích từng mẫu dùng `recomputed/representative_errors.csv` và các tệp dự đoán kiểm thử của ba cấu hình. Thông tin về dữ liệu và giao thức lấy từ `experiments/week_3_4/RESULTS_20261129.md` và `experiments/week_3_4/README.md`.
