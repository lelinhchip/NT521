"""Archived predictions only. The live reviewer continues to use the holdout checkpoints."""
import altair as alt
import pandas as pd
import streamlit as st

from analysis_ui import compact_table, dec, label, pct
from engine import ALL
from experiments.small_cv5.verify import FOLDS, ROOT, load_report, read_csv
from experiments.small_cv5.learning_rate import NEW, RUN, PAPER, combined, effects

NAMES = {"tfidf": ALL["baseline"], "frozen": ALL["frozen"], "fine-tune": ALL["fine-tune"]}
CV_NAMES = {NEW: "Fine-tune 1e-5", "fine-tune": "Fine-tune 5e-5", "frozen": "Frozen", "tfidf": "TF-IDF + LR"}
HEADERS = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall",
           "f1": "F1", "macro_f1": "Macro-F1", "roc_auc": "ROC-AUC"}


@st.cache_data(show_spinner=False)
def verified_report():
    return load_report()


@st.cache_data(show_spinner=False)
def four_models():
    return combined()


def percent(value):
    return dec(100 * float(value), 2)


def comparison(holdout):
    paper_view()
    averages, _, _, _ = four_models()
    st.markdown("#### Small · 177 mẫu và 5 fold")
    st.caption("17/12 dùng 177 mẫu test cố định. Hai lần 5-fold dùng lại cùng 846 nhóm mã.")
    rows = []
    for m, name in CV_NAMES.items():
        old = None if m == NEW else holdout["baseline" if m == "tfidf" else m]["metrics"]
        pairs = [v for k in ("accuracy", "recall", "f1")
                 for v in (pct(old[k]) if old else "—", pct(float(averages[m][k + "_mean"])))]
        rows.append([name, *pairs])
    compact_table(["Mô hình", "Acc · 177", "Acc · 5-fold", "Recall · 177", "Recall · 5-fold",
                   "F1 · 177", "F1 · 5-fold"], rows)
    st.caption("Fine-tune 1e-5 đã chạy 5-fold trên Small và Large Public. Demo trực tiếp dùng checkpoint 17/12. "
               "Các tập test khác nhau nên không dùng chênh lệch giữa hai cột để đo mức cải thiện.")


def by_fold(folds):
    key = st.selectbox("Chỉ số theo fold", list(HEADERS), format_func=HEADERS.get, key="fold_metric")
    points = pd.DataFrame([{"Fold": r["fold"][-1], "Mô hình": CV_NAMES[r["model"]],
                            "Điểm": float(r[key])} for r in folds])
    chart = alt.Chart(points).mark_line(point=True, strokeWidth=2.4).encode(
        x=alt.X("Fold:O", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Điểm:Q", title=HEADERS[key], axis=alt.Axis(format=".0%"), scale=alt.Scale(zero=False)),
        color=alt.Color("Mô hình:N", scale=alt.Scale(domain=list(CV_NAMES.values()),
                        range=["#00796b", "#a8472d", "#375bc2", "#7853a0"]), legend=alt.Legend(title=None, orient="bottom", columns=2)),
        tooltip=["Mô hình:N", "Fold:O", alt.Tooltip("Điểm:Q", format=".2%")])
    st.altair_chart(chart.properties(height=215), use_container_width=True, theme=None)


def lookup(rows):
    with st.expander("Tra cứu 1.183 bản vá theo mô hình, fold và loại lỗi"):
        a, b, c = st.columns(3)
        model = a.selectbox("Mô hình", list(CV_NAMES), format_func=CV_NAMES.get, key="cv_model")
        fold = b.selectbox("Tập test", ["Tất cả", *FOLDS], key="cv_fold")
        kind = c.selectbox("Kết quả", ["Tất cả", "Bỏ sót", "Báo nhầm", "Dự đoán đúng"], key="cv_kind")
        query = st.text_input("Tìm ID", placeholder="Ví dụ small-00453", key="cv_id").strip().lower()
        output = []
        for r in rows:
            if r["model"] != model or fold not in ("Tất cả", r["fold"]) or query not in r["id"]:
                continue
            actual, pred = int(r["label"]), int(r["prediction"])
            state = "Dự đoán đúng" if actual == pred else ("Bỏ sót" if pred else "Báo nhầm")
            if kind in ("Tất cả", state):
                output.append({"ID": r["id"], "Fold": r["fold"], "Nhãn thật": label(actual),
                               "Dự đoán": label(pred), "P(Correct)": round(float(r["p_correct"]), 6),
                               "Kết quả": state})
        st.caption(f"{CV_NAMES[model]} · {len(output)} mẫu khớp bộ lọc")
        if output:
            st.dataframe(pd.DataFrame(output), width="stretch", hide_index=True, height=265)
    a, b = st.columns(2)
    a.download_button("4.732 dự đoán · đủ 4 cấu hình", (RUN / "oof_predictions.csv").read_bytes(),
                      "NT521_Small_4_models.csv", "text/csv", on_click="ignore")
    b.download_button("3.549 dự đoán gốc · 23/12", (ROOT / "oof_predictions.csv").read_bytes(),
                      "NT521_Small_CV5_OOF.csv", "text/csv", on_click="ignore")


def cross_validation():
    means, folds, rows, matrices = four_models()
    st.markdown("#### APPT Small · 5 fold theo nhóm")
    st.caption("1.183 bản vá · 846 nhóm · Trung bình ± độ lệch chuẩn mẫu (%) · Lớp dương là Overfitting (0).")
    summary = [[name] + [percent(means[m][k+"_mean"]) + " ± " + percent(means[m][k+"_std"])
                         for k in HEADERS] for m, name in CV_NAMES.items()]
    compact_table(["Mô hình", *HEADERS.values()], summary, CV_NAMES[NEW])
    st.caption("Hai mức 1e-5 và 5e-5 là tốc độ học của BERT. BiLSTM và lớp tuyến tính đều dùng 5e-5. "
               "Xem mục Learning rate để so sánh từng fold và kiểm tra độ tin cậy.")
    left, right = st.columns([1, 1.1], gap="large")
    with left:
        by_fold(folds)
    with right:
        st.markdown("#### Kết quả gộp trên 1.183 mẫu")
        st.caption("Mỗi bản vá được kiểm thử đúng một lần cho mỗi mô hình.")
        counts = []
        for m, name in CV_NAMES.items():
            (tp, fn), (fp, tn) = matrices[m]
            counts.append([name, tp + tn, tp, fn, fp, tn])
        compact_table(["Mô hình", "Đúng", "TP", "FN", "FP", "TN"], counts)
        st.caption("TP và TN là số mẫu Overfitting và Correct phân loại đúng. FN là bỏ sót, FP là báo nhầm.")
        st.write("So với Fine-tune 5e-5, **Fine-tune 1e-5** bỏ sót ít hơn **50** bản vá sai "
                 "và giảm **10** cảnh báo nhầm. Mô hình mới đúng thêm 12 mẫu so với Frozen.")
    st.caption("Đây là dự đoán đã lưu trên Kaggle. Tab Duyệt bản vá dùng checkpoint của lần chia ngày 17/12.")
    lookup(rows)


def learning_rate_view():
    _, folds, rows, _ = four_models()
    stats = effects(rows)
    st.markdown("#### Small · Giảm tốc độ học BERT từ 5e-5 xuống 1e-5")
    st.caption("Hai lượt Fine-tune dùng cùng 5 fold, seed 42, batch 4, AdamW và 10 epoch. "
               "BiLSTM và lớp tuyến tính giữ 5e-5. Chọn epoch bằng Macro-F1 validation.")
    a, b, c = st.columns(3)
    a.metric("Accuracy trung bình", "70,08%", "+5,07 điểm")
    b.metric("F1 Overfitting", "73,75%", "+5,42 điểm")
    c.metric("Đúng thêm trên 1.183 ID", stats["fixed"] - stats["regressed"])
    st.write(f'{stats["fixed"]} mẫu từ sai thành đúng, {stats["regressed"]} mẫu từ đúng thành sai. '
             "Riêng fold 1 đóng góp 30 trong 60 mẫu đúng thêm.")
    metric = st.selectbox("So sánh trên test", list(HEADERS), format_func=HEADERS.get, key="lr_metric")
    scores = {(r["model"], r["fold"]): r for r in folds}
    table = []
    for f in FOLDS:
        old, new = [scores[m, f] for m in ("fine-tune", NEW)]
        x, y = float(old[metric]), float(new[metric])
        table.append([f, int(float(old["epoch"])), int(float(new["epoch"])), pct(x), pct(y),
                      f"{100*(y-x):+.2f}".replace(".", ",")])
    compact_table(["Fold", "Epoch cũ", "Epoch mới", "5e-5", "1e-5", "Chênh lệch (điểm %)"], table)
    st.caption("Trung bình 5 fold tăng so với Fine-tune cũ. So với Frozen, bản mới đúng thêm 12 mẫu. "
               "Khoảng 95% của chênh lệch Accuracy gộp theo nhóm mã là −1,86 đến +3,79 điểm, bao gồm 0.")
    with st.expander("Kiểm tra quá trình học và độ tin cậy", expanded=True):
        history = pd.read_csv(RUN / "epochs.csv")
        field = st.radio("Theo dõi qua 10 epoch", ["val_macro_f1", "val_bce", "train_bce"],
                         format_func={"val_macro_f1": "Macro-F1 validation", "val_bce": "BCE validation",
                                      "train_bce": "BCE train"}.get, horizontal=True, key="lr_hist")
        curve = history[history.model != "frozen"].pivot_table(
            index="epoch", columns="model", values=field, aggfunc="mean").rename(columns=CV_NAMES)
        st.line_chart(curve, x_label="Epoch", y_label="Trung bình 5 fold", height=235)
        st.caption("BCE càng thấp càng tốt. Ở bản mới, BCE train giảm trong khi BCE validation "
                   "tăng từ 0,616 ở epoch 2 lên 1,096 ở epoch 10. Đây là dấu hiệu quá khớp.")
        compact_table(["Mô hình", "Sai với điểm ≥ 0,90", "Brier ↓"], [
            [CV_NAMES[m], stats[m]["confident"], dec(stats[m]["brier"], 3)]
            for m in ("fine-tune", NEW)])
        st.write("Đếm lỗi khi mô hình gán điểm từ 0,90 cho lớp dự đoán. Brier đo sai số bình phương "
                 "trung bình của P(Correct) trên 1.183 ID. Bản mới phân loại đúng nhiều hơn, "
                 "nhưng điểm xác suất kém chính xác hơn.")
    for col, (name, title) in zip(st.columns(3), [
            ("matched_samples.csv", "Đối chiếu từng ID"), ("epochs.csv", "Lịch sử huấn luyện"),
            ("NT521_Small_5Fold_Ket_qua_FineTune_1e-5.pdf", "Báo cáo PDF")]):
        col.download_button(title, (RUN / name).read_bytes(), name,
                            "application/pdf" if name.endswith(".pdf") else "text/csv", on_click="ignore")


def paper_view():
    st.markdown("#### Đối chiếu với APPT · Bảng VII")
    dataset = st.radio("Bộ dữ liệu APPT", ["Small", "Large"], key="paper_set", horizontal=True)
    names = {**CV_NAMES, "tfidf-cpu": "TF-IDF + LR", "no-fine-tuning": "Bỏ fine-tuning", "APPT": "APPT"}
    table = []
    from large_cv5_ui import DATA
    paper = DATA / "paper_comparison.csv"
    for r in read_csv(paper):
        if r["dataset"] == dataset:
            values = [r[k+"_pct"].replace(".", ",")+"%" for k in HEADERS if k != "macro_f1"]
            title = names[r["model"]]
            if dataset == "Large" and r["protocol"] == "grouped-holdout" and r["model"] == "fine-tune":
                title = "Fine-tune ngày 23/12"
            table.append([r["source"]+" · "+title, *values])
    compact_table(["Nguồn · mô hình", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"],
                  table, "NT521 · Fine-tune 1e-5" if dataset == "Small" else "NT521 CV5 · Fine-tune 1e-5")
    if dataset == "Small":
        st.write("Fine-tune 1e-5 thấp hơn APPT đầy đủ 9,64 điểm Accuracy và 8,01 điểm F1. "
                 "Hai bên cùng dùng 1.183 mẫu và 5 fold. Chưa xác nhận các ID trong từng fold trùng nhau.")
    else:
        st.write("Bài báo dùng 49.694 mẫu. Nhóm có 9.939 mẫu Large Public. NT521 là lần chia cố định 1.491 mẫu test, "
                 "NT521 CV5 là trung bình 5 fold. Fine-tune 1e-5 đạt Accuracy 98,90%. Hai tập dữ liệu khác nhau nên chỉ đối chiếu mô tả.")
    st.caption("Bỏ fine-tuning là biến thể gần nhất với Frozen. Bảng chỉ dùng để tham khảo giữa các quy trình khác nhau. "
               "[Bảng VII của Zhang và cộng sự](https://wssun.github.io/papers/2024-TSE-APPT.pdf#page=13)")
    st.download_button("Tải bảng đối chiếu APPT", paper.read_bytes(), paper.name, "text/csv", on_click="ignore")
