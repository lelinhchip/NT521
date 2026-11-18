# NT521 · APPT

Thực nghiệm dự đoán bản vá đúng hay bị overfitting trên APPT Small. Nhóm so sánh TF-IDF + Logistic Regression, APPT đóng băng BERT và APPT fine-tune BERT trên cùng bộ chia gồm 829 mẫu train, 177 mẫu validation và 177 mẫu test.

| Mô hình | F1 overfitting · CPU | F1 overfitting · Tesla T4 |
| --- | ---: | ---: |
| TF-IDF + Logistic Regression | 60,00% | — |
| APPT đóng băng BERT | 70,80% | 70,80% |
| APPT fine-tune BERT | 65,42% | 64,22% |

Baseline chạy trên CPU. Hai lượt APPT CPU và GPU được báo cáo riêng, cùng seed 42 và bộ chia đã khóa. Đây là pilot một epoch trên một split; bản đóng băng dự đoán toàn bộ test là overfitting.

- [Câu hỏi nghiên cứu, cách đánh giá và bảng kết quả](experiments/week_1_2/EVALUATION.md)
- [Dữ liệu và bộ chia](experiments/week_1_2/DATA.md)
- [Hướng dẫn chạy lại trên Windows](experiments/week_1_2/README.md)
- [Môi trường, thời gian và VRAM của các lượt CPU/GPU](experiments/week_1_2/MODEL.md)
- [Bảng so sánh GPU dạng CSV](appt_gpu_comparison.csv) · [Kết quả frozen](frozen/summary.json) · [Kết quả fine-tune](fine-tune/summary.json)

Mã nguồn APPT gốc tại [commit 7a254a223d1b999117ee6c204aca8089f6f88a75](https://github.com/iSEngLab/APPT/tree/7a254a223d1b999117ee6c204aca8089f6f88a75).
