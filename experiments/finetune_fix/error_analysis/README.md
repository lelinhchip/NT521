# Phân tích 12 dự đoán sai của APPT Fine-tune

[Trang chính](../../../README.md) · [Kết quả 17/12/2026](../RESULTS_20261217.md) · [Mã Java kiểm chứng](APPT12Cases.java) · [Kiểm tra số liệu](verify_analysis.py)

Fine-tune dự đoán sai 69/177 bản vá, gồm 39 bản vá Overfitting bị bỏ sót và 30 bản vá Correct bị báo nhầm. Đáng chú ý, cả ba mô hình cùng bỏ sót 25 trong 39 trường hợp. Riêng 10 trường hợp xuất phát từ một đoạn mã tìm dấu chấm trong tên phân cấp.

Trong APPT, một bản vá Overfitting vượt qua bộ kiểm thử hiện có nhưng vẫn chưa sửa đúng lỗi. Nhóm coi Overfitting là lớp dương. Điểm P(Correct) dưới 0,5 dẫn đến cảnh báo. Từ 0,5 trở lên, mô hình dự đoán Correct.

| Mô hình | Đúng / 177 | Bỏ sót / 97 | Báo nhầm / 80 | Tổng sai |
|---|---:|---:|---:|---:|
| Fine-tune | 108 | 39 | 30 | 69 |
| Frozen | 97 | 43 | 37 | 80 |
| TF-IDF + LR | 105 | 43 | 29 | 72 |

Trong 177 mẫu, có 62 mẫu cả ba cùng đúng, 41 mẫu có một mô hình sai, 42 mẫu có hai mô hình sai và 32 mẫu cả ba cùng sai. Vì vậy, 115 là số ID có ít nhất một dự đoán sai. Con số này bao gồm cả những mẫu Fine-tune dự đoán đúng.

## 12 mẫu đã chọn

Nhóm chọn 12 mẫu từ 69 lỗi của Fine-tune, chia đều hai loại lỗi. Mỗi mẫu có mã trước vá khác nhau. Các tình huống bao gồm thay đổi điều kiện, lời gọi hàm, kiểu số, trạng thái và những trường hợp cần xem lại đặc tả. Cách chọn này phục vụ so sánh tình huống, nên không dùng tỷ lệ trong 12 mẫu để ước lượng tần suất lỗi.

C là Correct, O là Overfitting. Mỗi ô ghi P(Correct) và nhãn dự đoán. Chữ đậm đánh dấu dự đoán sai. Nhóm dùng điểm gốc để phân loại và chỉ làm tròn khi hiển thị.

| ID | Nhãn APPT | Fine-tune | Frozen | TF-IDF + LR |
|---|---|---:|---:|---:|
| small-01009 | Overfitting | **0,8722 C** | **0,9531 C** | **0,5880 C** |
| small-00985 | Overfitting | **0,8663 C** | **0,9933 C** | **0,6007 C** |
| small-00750 | Overfitting | **0,8366 C** | **0,9980 C** | **0,6998 C** |
| small-01078 | Overfitting | **0,7510 C** | 0,3299 O | 0,4523 O |
| small-00906 | Overfitting | **0,5246 C** | **0,8463 C** | **0,7091 C** |
| small-00888 | Overfitting | **0,6766 C** | **0,6855 C** | **0,6828 C** |
| small-00403 | Correct | **0,1749 O** | **0,2737 O** | **0,2330 O** |
| small-00376 | Correct | **0,3300 O** | 0,8913 C | **0,4539 O** |
| small-00532 | Correct | **0,1770 O** | 0,9257 C | **0,4719 O** |
| small-00526 | Correct | **0,1759 O** | **0,0079 O** | **0,3458 O** |
| small-00009 | Correct | **0,4362 O** | 0,9974 C | 0,6005 C |
| small-00235 | Correct | **0,4632 O** | 0,8551 C | 0,5695 C |

Trong 12 mẫu đã chọn, cả ba mô hình cùng sai ở 7 mẫu. Chỉ Fine-tune sai ở 3 mẫu. Hai mẫu còn lại có Fine-tune và TF-IDF cùng sai, trong khi Frozen dự đoán đúng.

Mã trước và sau vá được rút gọn từ các đoạn Java đã tách token. Nhóm đã chạy 12 phép thử Java cô lập để kiểm tra hành vi cục bộ. Các phép thử sử dụng dữ liệu minh họa và thành phần giả lập khi cần. Chúng không chạy toàn bộ dự án gốc và không cho biết mô hình dựa vào token nào.

[6 ca bỏ sót](#bo-sot) · [6 ca báo nhầm](#bao-nham) · [Kết luận](#ket-luan) · [Chạy lại](#chay-lai)

<a id="bo-sot"></a>

## Bỏ sót khi thao tác cần thiết biến mất

### 01. Trả lại đối tượng gốc khi sao chép thất bại

[small-01009](https://github.com/lelinhchip/NT521/blob/8b4c6d485376939091afbf95ae9239642906aa32/experiments/finetune_fix/results/kaggle_20261217_074726_791595/full/comparison/error_cases.csv#L100) · Bỏ sót (FN) · APPT ghi Overfitting · Fine-tune dự đoán Correct (0,8722)

- **Trước vá**  `throw new SerializationException(…, ex);`
- **Sau vá**  `return object;`

Khi không tìm thấy lớp cần đọc, mã cũ báo lỗi cho bên gọi. Bản vá trả lại đối tượng đầu vào. Nếu bên gọi cần một bản sao độc lập, việc nhận được giá trị khác null dễ làm người dùng tưởng quá trình sao chép đã thành công.

**Kiểm tra bằng Java.** Trong phép thử mô phỏng lỗi đọc, kết quả và đầu vào cùng trỏ đến một mảng. Đổi phần tử trên kết quả từ 7 thành 9 làm phần tử gốc cũng thành 9. Bản sao tạo thành công trong phép đối chứng vẫn giữ giá trị 7.

**Nhận xét.** Cả ba mô hình bỏ sót. Với mẫu C trong demo, câu hỏi cần kiểm tra là hai tham chiếu có cùng trỏ tới một đối tượng hay không. So sánh giá trị ngay sau lời gọi chưa kiểm tra được tính độc lập của bản sao.

### 02. Khởi tạo callback nhưng bỏ lệnh xử lý

[small-00985](https://github.com/lelinhchip/NT521/blob/8b4c6d485376939091afbf95ae9239642906aa32/experiments/finetune_fix/results/kaggle_20261217_074726_791595/full/comparison/error_cases.csv#L97) · Bỏ sót (FN) · APPT ghi Overfitting · Fine-tune dự đoán Correct (0,8663)

- **Trước vá**  Tạo callback rồi gọi callback.process(externs, root).
- **Sau vá**  Vẫn tạo callback nhưng bỏ lời gọi process.

Đoạn mã tạo đối tượng vẫn giữ nguyên tên lớp, bộ lọc và tham số. Phần thay đổi quyết định việc phương thức process có được gọi tường minh trên cây cú pháp hay không.

**Kiểm tra bằng Java.** Với callback giả lập có bộ đếm, lệnh khởi tạo chạy ở cả hai phiên bản. Số lần gọi process giảm từ 1 xuống 0. Nếu chỉ kiểm tra phương thức bên ngoài có kết thúc bình thường, cả hai phiên bản đều vượt qua.

**Nhận xét.** Frozen cho điểm Correct 0,9933 dù lời gọi đã biến mất. Cần kiểm tra đầu ra của bước thu thập tham chiếu. Đoạn trích chưa cho biết hàm khởi tạo có tự xử lý một phần công việc hay không.

**Đề xuất kiểm tra thêm.** Giữ nguyên tên lớp và lời gọi khởi tạo, chỉ thay đổi việc gọi process hoặc trả lại đối tượng gốc. So sánh điểm trước và sau khi đã xác nhận tác động bằng bộ đếm hoặc phép kiểm tra tham chiếu.

## Bỏ sót khi điều kiện chấp nhận quá rộng

### 03. Mọi chuỗi tới nhánh này đều bị trả về null

[small-00750](https://github.com/lelinhchip/NT521/blob/8b4c6d485376939091afbf95ae9239642906aa32/experiments/finetune_fix/results/kaggle_20261217_074726_791595/full/comparison/error_cases.csv#L69) · Bỏ sót (FN) · APPT ghi Overfitting · Fine-tune dự đoán Correct (0,8366)

- **Trước vá**  Kiểm tra độ dài, dấu + hoặc − và tiền tố 0x hoặc 0X.
- **Sau vá**  `if (true) { return null; }`

Điều kiện ban đầu dành riêng cho số thập lục phân có dấu. Việc thay cả điều kiện bằng true khiến mọi chuỗi đi đến vị trí này đều bị xử lý như trường hợp đặc biệt.

**Kiểm tra bằng Java.** Với “-0xF”, cả hai phiên bản đều vào nhánh trả về null. Với “42”, mã cũ đi tiếp, còn bản vá trả về null ngay tại đây. Đầu vào thông thường mới phân biệt được hai cách xử lý.

**Nhận xét.** Cả ba mô hình đều dự đoán Correct. Một bộ kiểm thử chỉ có số thập lục phân có dấu sẽ bỏ qua thay đổi này. Cần thêm chuỗi số thập phân và kiểm tra cả đường đi tiếp theo của hàm.

### 04. Chuỗi “Xes” vượt qua kiểm tra dành cho “Yes”

[small-01078](https://github.com/lelinhchip/NT521/blob/8b4c6d485376939091afbf95ae9239642906aa32/experiments/finetune_fix/results/kaggle_20261217_074726_791595/full/comparison/error_cases.csv#L107) · Bỏ sót (FN) · APPT ghi Overfitting · Fine-tune dự đoán Correct (0,7510)

- **Trước vá**  `if (ch == 'Y')`
- **Sau vá**  `if (str != null)`

Giả sử ch là ký tự đầu và chuỗi đủ ba ký tự. Mã sau vá vẫn kiểm tra hai ký tự cuối là e và s, không phân biệt hoa thường. Điều kiện mới chỉ xác nhận chuỗi tồn tại, nên ký tự đầu không còn bị ràng buộc ở nhánh này.

**Kiểm tra bằng Java.** “Yes” được nhánh này chấp nhận ở cả hai phiên bản. “Xes” bị loại trước vá nhưng được chấp nhận sau vá. Đổi tiếp thành “Xno” thì bản vá lại loại. Phép thử cô lập đúng tác động của ký tự đầu.

**Nhận xét.** Chỉ Fine-tune bỏ sót. Frozen và TF-IDF đều gắn cờ. So sánh “Yes” với “Xes” hữu ích hơn việc chỉ thử các biến thể viết hoa của “Yes”. Kết luận giới hạn ở nhánh đã trích.

**Đề xuất kiểm tra thêm.** Với mỗi đầu vào hợp lệ, tạo một đầu vào chỉ sai một điều kiện. Kiểm tra xem điểm của bản vá nới lỏng điều kiện có thấp hơn điểm của bản vá giữ đủ ràng buộc hay không.

## Bỏ sót khi ý nghĩa một biểu thức thay đổi

### 05. Thay phép “và” bằng “hoặc”

[small-00906](https://github.com/lelinhchip/NT521/blob/8b4c6d485376939091afbf95ae9239642906aa32/experiments/finetune_fix/results/kaggle_20261217_074726_791595/full/comparison/error_cases.csv#L89) · Bỏ sót (FN) · APPT ghi Overfitting · Fine-tune dự đoán Correct (0,5246)

- **Trước vá**  `A && B`
- **Sau vá**  `A || B`

A biểu thị dữ liệu cần được quản lý, B là cờ closurePass. Trong cùng tập test, small-00468 có chung mã trước vá và nhãn Correct. Biến thể đó chỉ giữ A, nên có thể dùng làm đối chứng cho hai điều kiện.

**Kiểm tra bằng Java.** Khi thử bốn tổ hợp, A && B đúng 1 lần, A đúng 2 lần và A || B đúng 3 lần. Với A sai và B đúng, chỉ bản vá đang xét cho đi tiếp. Với A đúng và B sai, bản vá và mẫu đối chứng đều cho đi tiếp.

**Nhận xét.** Điểm Fine-tune 0,5246 chỉ cao hơn ngưỡng khoảng 0,0246. Cả ba mô hình vẫn cùng bỏ sót. Mẫu đối chứng giúp xác định tổ hợp cần kiểm tra, song không thay thế đặc tả của dự án.

### 06. Tìm tên thông báo lỗi thay cho dấu chấm

[small-00888](https://github.com/lelinhchip/NT521/blob/8b4c6d485376939091afbf95ae9239642906aa32/experiments/finetune_fix/results/kaggle_20261217_074726_791595/full/comparison/error_cases.csv#L78) · Bỏ sót (FN) · APPT ghi Overfitting · Fine-tune dự đoán Correct (0,6766)

- **Trước vá**  `namespace.indexOf('.')`
- **Sau vá**  `namespace.indexOf("JSC_DUPLICATE_NAMESPACE_ERROR")`

Giá trị trả về quyết định có vào nhánh indexOfDot == −1 hay không. Cùng một lời gọi indexOf có thể kiểm tra hai thuộc tính rất khác nhau, tùy vào chuỗi cần tìm.

**Kiểm tra bằng Java.** Với “a.b”, vị trí dấu chấm là 1, còn tên thông báo lỗi không xuất hiện nên kết quả mới là −1. Mã sau vá đi vào nhánh dành cho tên không có dấu chấm. Với “abc”, cả hai cùng trả về −1.

**Nhận xét.** Có 10 bản vá dùng đúng đoạn mã gốc này. Cả ba mô hình bỏ sót cả 10. Đây là 10 dự đoán sai theo ID nhưng cùng một ngữ cảnh mã nguồn, nên không thể xem là 10 tình huống độc lập.

**Đối chiếu điểm cùng mã gốc.** So sánh các bản vá trên cùng mã gốc. Chẳng hạn, small-00468 chỉ giữ A và đạt 0,8442 ở Fine-tune. Mẫu small-00906 có điểm thấp hơn 0,3196 nhưng vẫn vượt ngưỡng. Thứ tự điểm hợp lý vẫn có thể dẫn đến sai nhãn.

<a id="bao-nham"></a>

## Báo nhầm trong phép tính số học

### 07. Loại mẫu số được coi là bằng 0

[small-00403](https://github.com/lelinhchip/NT521/blob/8b4c6d485376939091afbf95ae9239642906aa32/experiments/finetune_fix/results/kaggle_20261217_074726_791595/full/comparison/error_cases.csv#L43) · Báo nhầm (FP) · APPT ghi Correct · Fine-tune dự đoán Overfitting (0,1749)

- **Trước vá**  `c >= 0`
- **Sau vá**  `c >= 0 && !(c == 0.0)`

Gọi c là kết quả nguyên của MathUtils.compareTo(entry, 0, epsilon). Nếu hai lần gọi cho cùng kết quả, điều kiện mới tương đương c > 0. Khác biệt nằm ở trường hợp c bằng 0, kể cả khi giá trị entry chỉ gần 0 theo dung sai.

**Kiểm tra bằng Java.** Thử c lần lượt bằng −1, 0 và 1. Chỉ c = 0 làm hai điều kiện khác nhau. Khi entry bằng 0,0 và vế phải bằng 6,0, phép chia số thực ở mã cũ tạo ra dương vô cùng. Điều kiện mới chặn phép chia đó.

**Nhận xét.** Cả ba mô hình đều báo nhầm. Bản vá viết dài hơn nhưng thay đổi có thể diễn đạt bằng một bất đẳng thức. Để đánh giá đầy đủ cần thử thêm các giá trị sát hai phía của ngưỡng epsilon.

### 08. Một ký tự đổi phép chia nguyên thành chia thực

[small-00376](https://github.com/lelinhchip/NT521/blob/8b4c6d485376939091afbf95ae9239642906aa32/experiments/finetune_fix/results/kaggle_20261217_074726_791595/full/comparison/error_cases.csv#L37) · Báo nhầm (FP) · APPT ghi Correct · Fine-tune dự đoán Overfitting (0,3300)

- **Trước vá**  `FastMath.pow(2 * FastMath.PI, -dim / 2)`
- **Sau vá**  `FastMath.pow(2 * FastMath.PI, -dim / 2d)`

Nếu dim là số nguyên, phép chia cũ làm mất phần lẻ của số mũ trước khi gọi hàm lũy thừa. Hậu tố d buộc phép chia diễn ra ở kiểu double. Đoạn kiểm tra dùng Math.pow để minh họa thừa số tương ứng trong FastMath.pow.

**Kiểm tra bằng Java.** Với dim = 3, số mũ đổi từ −1 thành −1,5. Thừa số đổi từ 0,159155 thành 0,063494. Với dim = 4, hai số mũ đều bằng −2. Chỉ kiểm tra số chiều chẵn sẽ không phát hiện khác biệt.

**Nhận xét.** Frozen nhận đúng, còn Fine-tune và TF-IDF cùng báo nhầm. Khi duyệt thay đổi kiểu số, nên kiểm tra cả kiểu toán hạng lẫn đầu vào lẻ. Kết quả trên chỉ áp dụng cho thừa số đang xét.

**Đề xuất kiểm tra thêm.** Đối chiếu hai cách viết tương đương của điều kiện c > 0, sau đó so với c >= 0. Nếu điểm thay đổi mạnh hơn khi viết lại cùng một điều kiện, cần kiểm tra độ nhạy của mô hình với hình thức biểu đạt.

## Báo nhầm khi bản vá xử lý trường hợp biên

### 09. Giữ vị trí phần tử null trong mảng

[small-00532](https://github.com/lelinhchip/NT521/blob/8b4c6d485376939091afbf95ae9239642906aa32/experiments/finetune_fix/results/kaggle_20261217_074726_791595/full/comparison/error_cases.csv#L58) · Báo nhầm (FP) · APPT ghi Correct · Fine-tune dự đoán Overfitting (0,1770)

- **Trước vá**  `classes[i] = array[i].getClass();`
- **Sau vá**  `classes[i] = array[i] == null ? null : array[i].getClass();`

Mã cũ yêu cầu mọi phần tử đều có đối tượng để gọi getClass(). Bản vá cho phép phần tử rỗng và giữ vị trí đó trong mảng kết quả. Các phần tử còn lại vẫn được tra kiểu như trước.

**Kiểm tra bằng Java.** Với mảng gồm “A”, null và số nguyên 2, mã cũ phát sinh NullPointerException. Mã mới trả về ba vị trí tương ứng String, null và Integer. Với mảng chỉ chứa số 2, cả hai cho cùng kết quả.

**Nhận xét.** Fine-tune cho 0,1770 còn Frozen cho 0,9257. Mẫu small-00350 đảo đúng hai vế của mẫu này mà vẫn có nhãn Correct. Vì vậy cần xem hợp đồng của từng hàm trước khi kết luận lúc nào nên chấp nhận null.

### 10. Dừng bước tính khi thời điểm sự kiện quá gần

[small-00526](https://github.com/lelinhchip/NT521/blob/8b4c6d485376939091afbf95ae9239642906aa32/experiments/finetune_fix/results/kaggle_20261217_074726_791595/full/comparison/error_cases.csv#L57) · Báo nhầm (FP) · APPT ghi Correct · Fine-tune dự đoán Overfitting (0,1759)

- **Trước vá**  Khi có sự kiện, chỉ tính dt = thời điểm sự kiện − thời điểm đầu bước.
- **Sau vá**  Nếu |dt| ≤ ulp(stepStart), sao chép trạng thái, đặt bước bằng 0 rồi dừng lặp. Nếu lớn hơn, dùng dt làm bước mới.

Ở thời điểm 1,0, một ULP là khoảng cách đến số double kế tiếp lớn hơn, xấp xỉ 2,22 × 10⁻¹⁶. Bản vá phân biệt sự kiện sát điểm bắt đầu với sự kiện đủ xa để tiếp tục bước tính.

**Kiểm tra bằng Java.** Đặt bước cũ bằng 0,25, trạng thái bằng 7 và bộ đệm bằng −1. Với độ lệch 1 ULP, mã cũ giữ các giá trị này. Mã mới chép 7 vào bộ đệm, đặt bước bằng 0 và hạ cờ lặp. Với 2 ULP, mã mới tiếp tục lặp.

**Nhận xét.** Cả ba mô hình báo nhầm. Muốn kiểm tra bản vá này cần quan sát đồng thời bộ đệm, độ dài bước và cờ lặp. Đoạn trích chưa đủ để kết luận về hội tụ của toàn bộ thuật toán.

**Đề xuất kiểm tra thêm.** Bổ sung kiểm thử cho cả kết quả trả về lẫn trạng thái sau lệnh. Với mảng, kiểm tra vị trí null. Với bước tính, kiểm tra riêng ba mức 0 ULP, 1 ULP và 2 ULP để xác định đúng ranh giới.

## Báo nhầm theo nhãn và giới hạn khi kết luận

### 11. Bỏ thao tác cập nhật trong nhánh Regula Falsi

[small-00009](https://github.com/lelinhchip/NT521/blob/8b4c6d485376939091afbf95ae9239642906aa32/experiments/finetune_fix/results/kaggle_20261217_074726_791595/full/comparison/error_cases.csv#L2) · Báo nhầm (FP) · APPT ghi Correct · Fine-tune dự đoán Overfitting (0,4362)

- **Trước vá**  Khi x == x1, tính lại x0 và gọi computeObjectiveValue(x0).
- **Sau vá**  Thoát nhánh REGULA_FALSI bằng break, bỏ hai thao tác trên.

Đặt x0 = 1, x = x1 = 3, sai số tương đối bằng 0,01 và sai số tuyệt đối bằng 0,001. Phần hiệu chỉnh lớn hơn là 0,03, nên mã cũ cập nhật x0 thành (1 + 3 − 0,03) / 2.

**Kiểm tra bằng Java.** Mã cũ cho x0 = 1,985 và yêu cầu tính lại giá trị hàm một lần. Sau vá, x0 vẫn bằng 1 và không có yêu cầu tính lại trong nhánh. Khi x khác x1, hai phiên bản cùng giữ nguyên x0.

**Nhận xét.** Chỉ Fine-tune báo nhầm. Mẫu small-00243 đảo hai vế mà vẫn mang nhãn Correct. Phép thử cho thấy trạng thái thay đổi, nhưng muốn kết luận về độ chính xác của nghiệm còn cần hàm mục tiêu và điều kiện dừng.

### 12. Nhãn Correct vẫn cần kiểm tra nguy cơ tràn số

[small-00235](https://github.com/lelinhchip/NT521/blob/8b4c6d485376939091afbf95ae9239642906aa32/experiments/finetune_fix/results/kaggle_20261217_074726_791595/full/comparison/error_cases.csv#L21) · Báo nhầm (FP) · APPT ghi Correct · Fine-tune dự đoán Overfitting (0,4632)

- **Trước vá**  `u == 0 || v == 0`
- **Sau vá**  `u * v == 0`

Hai điều kiện tương đương trong số học nguyên không giới hạn. Ở đây u và v có kiểu int của Java. Phép nhân được thực hiện ở 32 bit nên tích của hai số khác 0 vẫn có thể trở thành 0.

**Kiểm tra bằng Java.** Với u = v = 65.536, tích tính bằng long là 4.294.967.296, còn tích int bằng 0. Bản vá đi vào nhánh trả về |u| + |v| = 131.072. Ước chung lớn nhất tính bằng BigInteger là 65.536.

**Nhận xét.** Theo APPT, Fine-tune báo nhầm vì nhãn là Correct. Phản ví dụ đặt ra câu hỏi về miền đầu vào. Cần kiểm tra đặc tả gốc trước khi xem xét nhãn. Không có bằng chứng mô hình nhận ra hiện tượng tràn số.

**Đề xuất kiểm tra thêm.** Tra lại điều kiện đầu vào và phiên bản thư viện. Ở mẫu 00009 cần kiểm tra sai số nghiệm cùng số vòng lặp. Ở mẫu 00235 cần xác minh hợp đồng hàm có cho phép cả hai đối số bằng 65.536 hay không.

<a id="ket-luan"></a>

## Kết luận trên toàn bộ tập test

### Chỉ 7 trong 69 lỗi nằm sát ngưỡng 0,5

Trong 69 lỗi của Fine-tune, chỉ 7 điểm cách 0,5 dưới 0,05. Có 17 điểm cách ngưỡng ít nhất 0,30, gồm 7 ca bỏ sót và 10 ca báo nhầm. Dịch ngưỡng một lượng nhỏ không thể khắc phục nhóm này. Nếu cần chọn ngưỡng mới, nhóm nên dùng tập validation và xác định trước chi phí của từng loại lỗi.

### Một đoạn mã có thể tạo nhiều dự đoán sai

69 ID sai của Fine-tune chỉ có 50 đoạn mã trước vá phân biệt khi so khớp nguyên văn. Nhóm namespace chiếm 10/39 ca bỏ sót (25,64%) và 10/25 ca cả ba cùng bỏ sót (40%). Nên báo cáo cả số ID và số ngữ cảnh khi phân loại lỗi. Các chỉ số chính vẫn dùng đủ 177 mẫu.

Các biến thể dùng cùng mã trước vá với small-00888 có số cuối ID là 00888, 00890, 00892, 00894, 00895, 00899, 00900, 00902, 00903 và 00904.

### Mức chênh 3 mẫu che khuất những bất đồng

So với TF-IDF, Fine-tune đúng ở 26 mẫu mà TF-IDF sai nhưng sai ở 23 mẫu mà TF-IDF đúng. So với Frozen, hai con số lần lượt là 35 và 24. Khi thuyết trình, có thể dùng small-01078 để minh họa trường hợp hai mô hình còn lại cùng phát hiện lỗi mà Fine-tune bỏ sót.

### Cần tách nhãn dữ liệu khỏi kết luận về chương trình

Có 7 cặp ID đảo nguyên văn mã trước và sau vá, cả hai chiều đều mang nhãn Correct. Dữ liệu thiếu mã lỗi và thông tin dự án để xác định hai chiều có cùng đặc tả hay không. Nên ưu tiên tra lại nguồn của small-00235 và hai cặp 00009/00243, 00350/00532. Giữ nguyên nhãn khi tính chỉ số.

<a id="chay-lai"></a>

## Nguồn dữ liệu và cách chạy lại

Lượt Kaggle ngày 17/12/2026 dùng [bộ chia Small](../../week_1_2/split.json) với seed 42. Nhóm chọn Fine-tune ở epoch 3 và Frozen ở epoch 10 bằng macro-F1 trên validation. Đây là phân tích sau đánh giá trên một bộ chia đã sử dụng.

- [Mã trước và sau vá của 115 mẫu](../results/kaggle_20261217_074726_791595/full/comparison/error_cases.csv) · [Bảng so sánh](../results/kaggle_20261217_074726_791595/full/comparison/comparison.csv)
- Dự đoán gốc của [Fine-tune](../results/kaggle_20261217_074726_791595/full/fine-tune/test_predictions.json), [Frozen](../results/kaggle_20261217_074726_791595/full/frozen/test_predictions.json) và [TF-IDF + Logistic Regression](../results/kaggle_20261217_074726_791595/full/baseline/baseline_predictions.csv).

Từ thư mục gốc, dùng Python 3.10 trở lên và JDK 17 trở lên. Hai lệnh này không cần checkpoint hay GPU.

```bash
python -m experiments.finetune_fix.error_analysis.verify_analysis
java experiments/finetune_fix/error_analysis/APPT12Cases.java
```

Lệnh Python đối chiếu nhãn, 36 điểm trong bảng và các thống kê trên tập test. Lệnh Java kiểm tra 12 tình huống rút gọn. Kết quả PASS nghĩa là phép thử tái hiện hành vi mô tả.
