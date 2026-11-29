# NT521 — Nghiên cứu và thực nghiệm APPT

Đồ án môn học nghiên cứu phương pháp dự đoán tính đúng đắn của bản vá phần mềm dựa trên bài báo *APPT: Boosting Automated Patch Correctness Prediction via Fine-Tuning Pre-Trained Models*. APPT nhận mã nguồn trước và sau khi vá, dự đoán bản vá đúng (Correct) hay bản vá chưa thực sự đúng dù vượt qua kiểm thử (Overfitting).

## Tiến độ và kết quả chính thức

Đã nghiệm thu 16/16 công việc tuần 1–4 (16/24 công việc toàn đồ án). Ba cấu hình được đánh giá trên cùng bộ dữ liệu APPT Small gồm 1.183 mẫu; 829 huấn luyện, 177 xác thực và 177 kiểm thử. Hai phiên bản APPT chạy đủ 10 epoch trên Kaggle Tesla T4, batch 4, tối đa 512 token, seed 42.

| Mô hình | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| TF-IDF + Logistic Regression | 59,32% | 65,06% | 55,67% | 60,00% | 0,6121 |
| APPT tinh chỉnh BERT (Fine-tune) | 54,80% | 54,80% | 100% | 70,80% | 0,5066 |
| APPT đóng băng BERT (Frozen) | 61,02% | 63,21% | 69,07% | 66,01% | 0,6720 |

Lớp dương khi tính Precision, Recall và F1 là Overfitting (nhãn 0). Fine-tune dự đoán toàn bộ tập kiểm thử là Overfitting, nên F1 cao không phản ánh khả năng phân biệt hai lớp tốt. Frozen đạt Accuracy và ROC-AUC cao nhất trong lượt thực nghiệm này. Chưa tái lập được hiệu năng của bài báo; nhóm sử dụng một bộ chia theo nhóm thay vì 5-fold cross-validation.

## Tài liệu cần đọc

| Nội dung | Tài liệu |
|---|---|
| Bàn giao và nghiệm thu tuần 1–4 | [HANDOFF_20261129.md](experiments/week_3_4/HANDOFF_20261129.md) |
| Kết quả chính thức và phân tích | [RESULTS_20261129.md](experiments/week_3_4/RESULTS_20261129.md) |
| Hướng dẫn huấn luyện, kiểm chứng và demo | [README tuần 3–4](experiments/week_3_4/README.md) |
| Dữ liệu, nhãn và cách chia | [DATA.md](experiments/week_1_2/DATA.md) |
| Giao thức đánh giá và kết quả chạy thử | [EVALUATION.md](experiments/week_1_2/EVALUATION.md) |
| Kiến trúc, môi trường và log chạy thử | [MODEL.md](experiments/week_1_2/MODEL.md) |
| Cài đặt môi trường Windows | [README tuần 1–2](experiments/week_1_2/README.md) |

## Minh chứng thực nghiệm chính thức

- [Bảng kết quả ba mô hình](experiments/week_3_4/results/kaggle_20261129_041839/recomputed/comparison.csv).
- [Ma trận nhầm lẫn](experiments/week_3_4/results/kaggle_20261129_041839/recomputed/confusion.vi.svg) · [Đường cong ROC](experiments/week_3_4/results/kaggle_20261129_041839/recomputed/roc.vi.svg).
- [Lịch sử huấn luyện 20 epoch](experiments/week_3_4/results/kaggle_20261129_041839/recomputed/epoch_history.csv).
- [Danh sách 128 mẫu sai](experiments/week_3_4/results/kaggle_20261129_041839/recomputed/error_cases.csv) · [12 mẫu đại diện](experiments/week_3_4/results/kaggle_20261129_041839/recomputed/representative_errors.csv).
- [Kiểm chứng hai checkpoint](experiments/week_3_4/results/kaggle_20261129_041839/recomputed/checkpoint_verification.json): 8/8 lượt dự đoán CPU khớp nhãn dự đoán GPU. Trọng số đã sao lưu ngoài Git.

Các tệp kết quả pilot một epoch của tuần 1–2 được giữ nguyên để đối chiếu lịch sử, không phải kết quả chính thức 10 epoch.

## Nguồn tham khảo

- [Bài báo APPT](https://arxiv.org/abs/2301.12453).
- [Mã nguồn gốc APPT tại commit 7a254a2](https://github.com/iSEngLab/APPT/tree/7a254a223d1b999117ee6c204aca8089f6f88a75).
- [Notebook Kaggle](https://www.kaggle.com/code/katelynn1906/nt521/edit).
- [Bảng tiến độ nhóm](https://docs.google.com/spreadsheets/d/10j8YRkCXDZDccRd_3zr-J2GQS7307SxriJtSUp04Pww/edit).

Tên file, tên hàm, nhãn, tham số và khóa JSON giữ nguyên tiếng Anh để tương thích với mã nguồn gốc và các minh chứng đã kiểm chứng. Các tài liệu giải thích sử dụng tiếng Việt; thuật ngữ chuyên ngành tiếng Anh được giữ kèm khi cần.

> Biểu đồ tiếng Việt là bản trình bày từ SVG gốc, chỉ dịch nhãn hiển thị (Sai = Overfitting, Đúng = Correct); dữ liệu, hình học và kết quả gốc không đổi.
