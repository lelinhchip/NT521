# Tuần 1–2 · Dữ liệu và cách chia tập APPT

## Kiểm kê dữ liệu

Trong Small, 0 mẫu thiếu đoạn trước vá, 0 mẫu thiếu đoạn sau vá và 0 mẫu thiếu nhãn hợp lệ. Có 6 dòng lặp lại một cặp trước/sau giống hệt trên tổng số 1.183 dòng.

| Tệp pickle gốc | Số mẫu | Nhãn `0` | Nhãn `1` | Đoạn trước vá phân biệt | Cặp trước/sau vá phân biệt | Trước vá giống sau vá |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [`dataset/Small/data_code.pkl`](../../dataset/Small/data_code.pkl) | 1.183 | 648 | 535 | 917 | 1.177 | 1 |
| [`dataset/Large/data_code_large.pkl`](https://github.com/iSEngLab/APPT/blob/7a254a223d1b999117ee6c204aca8089f6f88a75/dataset/Large/data_code_large.pkl) | 9.939 | 4.821 | 5.118 | 9.420 | 9.629 | 1.027 |

Các cột về trùng lặp dùng so sánh chuỗi nguyên bản. Mỗi tệp chứa ba danh sách cùng chiều dài theo thứ tự `buggy`, `fixed`, `label`. `buggy` và `fixed` là các đoạn Java trước và sau khi áp dụng bản vá. `fixed` là bản vá ứng viên và có thể mang nhãn `0`. Hai bộ đều kèm năm cặp tệp train/test. Các tệp chính không lưu mã bug, tên dự án hay đường dẫn nguồn.

- SHA-256 của Small `67aa5e8c3810269ed244ba3c5463de2b6ec6634f3c6cf7efb167dd46255ace31`
- SHA-256 của Large `8b2c92f2822f886d00e41930d93dbeef757ad0b1cef5bce514251bbe58242d5e`

### Xác minh nhãn bộ Small

| Lớp | Số mẫu | Nhãn gốc trong pickle | Nhãn sau chuyển đổi của APPT gốc | Nhãn trong thực nghiệm của nhóm |
| --- | ---: | ---: | ---: | ---: |
| `correct` | 535 | `1` | `0` | `1` |
| `overfitting` | 648 | `0` | `1` | `0` |
| Tổng | 1.183 | | | |

Đối chiếu mã tại commit APPT gốc `7a254a223d1b999117ee6c204aca8089f6f88a75`. Hàm `to_data` lưu `is_correct = -1` thành `0` và giữ nguyên các giá trị còn lại. `train.py` nạp train/test theo fold rồi áp dụng `0 if label == 1 else 1` cho cả hai tập. `test.py` áp dụng cùng phép đổi khi nạp dữ liệu để đánh giá checkpoint upstream. Số lượng theo lớp trong pickle Small khớp với Bảng 2 của bài báo. Tệp Large trong repo chứa 9.939 mẫu. Bảng 2 mô tả 49.694 mẫu Large. [Chuyển nhãn khi tạo dữ liệu](https://github.com/iSEngLab/APPT/blob/7a254a223d1b999117ee6c204aca8089f6f88a75/code/dataset_utils.py#L16-L27) · [Đổi nhãn khi train/evaluate theo fold](https://github.com/iSEngLab/APPT/blob/7a254a223d1b999117ee6c204aca8089f6f88a75/code/train.py#L179-L198) · [Đổi nhãn khi chạy test.py](https://github.com/iSEngLab/APPT/blob/7a254a223d1b999117ee6c204aca8089f6f88a75/code/test.py#L123-L136) · [Bảng 2 của bài báo](https://wssun.github.io/papers/2024-TSE-APPT.pdf#page=7)

Thực nghiệm của nhóm lưu nhãn gốc `0=overfitting`, `1=correct`. Điểm dự đoán biểu thị `P(correct)`. Với ngưỡng 0,5, điểm từ 0,5 trở lên được dự đoán là `correct`. Precision, recall và F1 chính dùng lớp `overfitting`, tức nhãn `0`. Ma trận nhầm lẫn xếp lớp theo thứ tự `[0, 1]` ở cả hàng nhãn thật và cột nhãn dự đoán. Bộ nạp giữ nguyên đoạn mã gốc. Bản sao chuẩn hóa khoảng trắng dùng để chia nhóm.

### Đọc mẫu trong tập train

Mã dưới đây trích từ [`dataset/Small/data_code.pkl`](../../dataset/Small/data_code.pkl) và được định dạng lại khoảng trắng cho dễ đọc. Nhãn phản ánh đánh giá của benchmark.

#### `small-00197` · `correct` · pickle `1`, APPT gốc sau chuyển đổi `0`

Trước khi vá

```java
public boolean isSupportLowerBoundInclusive() { return false; }
public boolean isSupportUpperBoundInclusive() { return true; }
```

Sau khi vá

```java
public boolean isSupportLowerBoundInclusive() { return true; }
public boolean isSupportUpperBoundInclusive() { return false; }
```

#### `small-00236` · `correct` · pickle `1`, APPT gốc sau chuyển đổi `0`

Trước khi vá

```java
public double percentageValue() { return 100 * doubleValue(); }
```

Sau khi vá

```java
public double percentageValue() { return multiply(100).doubleValue(); }
```

#### `small-00621` · `overfitting` · pickle `0`, APPT gốc sau chuyển đổi `1`

Trước khi vá

```java
for (int i = 0; i < sampleSize; i++) {
    out[i] = sample();
}
```

Sau khi vá

```java
if (false) {
    for (int i = 0; i < sampleSize; i++) {
        out[i] = sample();
    }
}
```

Sau chuẩn hóa khoảng trắng, Small có 1.170 cặp phân biệt. Một cặp chuẩn hóa trùng nhau có nhãn khác nhau (`small-00487` và `small-00729`). Hai dòng giữ nguyên nhãn gốc và cùng ở tập train. Dòng `small-00745` có hai đoạn giống hệt nhau và cũng ở train, với nhãn `0`.

## Bộ chia cố định cho lượt chạy thử

Mỗi fold Small do upstream phát hành bao phủ đủ 1.183 dòng gốc. Cả năm fold đều chia sẻ cặp buggy/fixed giống hệt nhau giữa train và test. Tách validation ra khỏi train của một fold vẫn có thể để lại các cặp hoặc đoạn trùng với test. [Các tệp train/test do APPT phát hành](https://github.com/iSEngLab/APPT/tree/7a254a223d1b999117ee6c204aca8089f6f88a75/dataset/Small)

| Fold upstream | Chuỗi buggy trùng giữa train/test | Cặp buggy/fixed trùng giữa train/test |
| ---: | ---: | ---: |
| 0 | 46 | 1 |
| 1 | 53 | 2 |
| 2 | 61 | 2 |
| 3 | 54 | 2 |
| 4 | 49 | 1 |

Fold `small-grouped-seed42-v1` là `fold0` của nhóm. Fold được tạo từ toàn bộ `dataset/Small/data_code.pkl` tại commit upstream đã nêu, với seed `42` và tỷ lệ mục tiêu 70/15/15. Hai mẫu thuộc cùng nhóm nếu chia sẻ bất kỳ đoạn buggy hoặc fixed nào sau khi chuẩn hóa khoảng trắng, kể cả khi một đoạn xuất hiện ở hai vai trò khác nhau. Các nhóm liên thông được gán nguyên khối, cân bằng tổng số mẫu và số mẫu mỗi nhãn. Các mẫu cùng bug hoặc dự án có thể xuất hiện ở nhiều tập khi đoạn mã khác nhau vì pickle thiếu metadata để nối các mẫu đó. Kết quả của nhóm áp dụng cho fold này.

| Tập | Số mẫu | Nhãn `0` | Nhãn `1` | Số nhóm |
| --- | ---: | ---: | ---: | ---: |
| Train | 829 | 454 | 375 | 593 |
| Validation | 177 | 97 | 80 | 126 |
| Test | 177 | 97 | 80 | 127 |
| Tổng | 1.183 | 648 | 535 | 846 |

[`split.json`](split.json) lưu chính xác ID theo khóa `splits.train`, `splits.val` (validation), `splits.test`, cùng tỷ lệ mục tiêu, seed và SHA-256 của Small. SHA-256 của manifest là `788ed42ee4a18c85e18b906dc58a09f8e34821b58b5650b3a769078fd8399960`. `small-00001` là dòng thứ nhất trong pickle gốc và các ID tiếp theo dùng cùng quy tắc. Cả 1.183 ID hợp lệ và xuất hiện đúng một lần. Giao giữa tập các đoạn mã đã chuẩn hóa bằng 0 cho cả ba cặp train–validation, train–test và validation–test.

Từ thư mục gốc, chạy Python 3.10 trở lên để kiểm tra checksum nguồn, danh sách ID, số lượng từng lớp, tính độc lập của các nhóm và khả năng tái tạo split.

```powershell
python experiments/week_1_2/data.py
python experiments/week_1_2/data.py --export-csv experiments/week_1_2/fold0.csv
```

Tệp CSV xuất từ manifest đã kiểm tra có các cột `sample_id`, `split`, `label` và dùng tên đầy đủ `validation` cho tập `val`. [Danh sách fold0 dạng CSV](fold0.csv)

> **Lưu ý:** Tài liệu tuần 1–2 ghi lại dữ liệu và giao thức chạy thử lịch sử. Xem [kết quả thực nghiệm chính thức 10 epoch](../week_3_4/RESULTS_20261129.md) và [hồ sơ nghiệm thu](../week_3_4/HANDOFF_20261129.md) cho trạng thái hiện tại.
