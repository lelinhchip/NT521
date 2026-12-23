"""Archived predictions only. The live reviewer continues to use the holdout checkpoints."""
import altair as alt
import pandas as pd
import streamlit as st

from analysis_ui import compact_table, dec, label, pct
from engine import ALL
from experiments.small_cv5.verify import FOLDS, ROOT, load_report

NAMES = {"tfidf": ALL["baseline"], "frozen": ALL["frozen"], "fine-tune": ALL["fine-tune"]}
HEADERS = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall",
           "f1": "F1", "macro_f1": "Macro-F1", "roc_auc": "ROC-AUC"}


@st.cache_data(show_spinner=False)
def verified_report():
    return load_report()


def percent(value):
    return dec(100 * float(value), 2)


def comparison(holdout):
    averages, _, _, _ = verified_report()
    st.markdown("#### Cùng dữ liệu Small, hai cách đánh giá")
    st.caption("Ngày 17/12 dùng 177 mẫu test cố định. Ngày 23/12 lấy trung bình 5 fold, mỗi fold có 236–237 mẫu test.")
    rows = []
    for m, name in NAMES.items():
        old = holdout["baseline" if m == "tfidf" else m]["metrics"]
        pairs = [v for k in ("accuracy", "recall", "f1")
                 for v in (pct(old[k]), pct(float(averages[m][k + "_mean"])))]
        rows.append([name, *pairs])
    compact_table(["Mô hình", "Acc · 177", "Acc · 5-fold", "Recall · 177", "Recall · 5-fold",
                   "F1 · 177", "F1 · 5-fold"], rows)
    st.write("Fine-tune dẫn đầu về Accuracy trên 177 mẫu. Khi xét trung bình 5 fold, "
             "TF-IDF dẫn đầu về Accuracy và Frozen dẫn đầu về F1 của lớp Overfitting.")
    st.caption("Hai thí nghiệm có tập huấn luyện và kiểm thử khác nhau. Chênh lệch điểm không đo trực tiếp mức cải thiện của mô hình.")


def by_fold(folds):
    key = st.selectbox("Chỉ số theo fold", list(HEADERS), format_func=HEADERS.get, key="fold_metric")
    points = pd.DataFrame([{"Fold": r["fold"][-1], "Mô hình": NAMES[r["model"]],
                            "Điểm": float(r[key])} for r in folds])
    chart = alt.Chart(points).mark_line(point=True, strokeWidth=2.4).encode(
        x=alt.X("Fold:O", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Điểm:Q", title=HEADERS[key], axis=alt.Axis(format=".0%"), scale=alt.Scale(zero=False)),
        color=alt.Color("Mô hình:N", scale=alt.Scale(domain=list(NAMES.values()),
                        range=["#bf6417", "#375bc2", "#00796b"]), legend=alt.Legend(title=None, orient="bottom")),
        tooltip=["Mô hình:N", "Fold:O", alt.Tooltip("Điểm:Q", format=".2%")])
    st.altair_chart(chart.properties(height=215), use_container_width=True, theme=None)


def lookup(rows):
    with st.expander("Tra cứu 1.183 bản vá theo mô hình, fold và loại lỗi"):
        a, b, c = st.columns(3)
        model = a.selectbox("Mô hình", list(NAMES), format_func=NAMES.get, key="cv_model")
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
        st.caption(f"{NAMES[model]} · {len(output)} mẫu khớp bộ lọc")
        if output:
            st.dataframe(pd.DataFrame(output), width="stretch", hide_index=True, height=265)
    st.download_button("Tải dự đoán của cả 3 mô hình", (ROOT / "oof_predictions.csv").read_bytes(),
                       "NT521_Small_CV5_OOF.csv", "text/csv", on_click="ignore")


def cross_validation():
    means, folds, rows, matrices = verified_report()
    st.markdown("#### APPT Small · 5 fold theo nhóm")
    st.caption("1.183 bản vá · 846 nhóm · Trung bình ± độ lệch chuẩn mẫu (%) · Lớp dương là Overfitting (0).")
    summary = [[name] + [percent(means[m][k+"_mean"]) + " ± " + percent(means[m][k+"_std"])
                         for k in HEADERS] for m, name in NAMES.items()]
    compact_table(["Mô hình", *HEADERS.values()], summary)
    left, right = st.columns([1, 1.1], gap="large")
    with left:
        by_fold(folds)
    with right:
        st.markdown("#### Kết quả gộp trên 1.183 mẫu")
        st.caption("Mỗi bản vá được kiểm thử đúng một lần cho mỗi mô hình.")
        counts = []
        for m, name in NAMES.items():
            (tp, fn), (fp, tn) = matrices[m]
            counts.append([name, tp + tn, tp, fn, fp, tn])
        compact_table(["Mô hình", "Đúng", "TP", "FN", "FP", "TN"], counts)
        st.caption("TP và TN là số mẫu Overfitting và Correct phân loại đúng. FN là bỏ sót, FP là báo nhầm.")
        st.write("**Frozen** phát hiện thêm **23** bản vá Overfitting so với TF-IDF, "
                 "đồng thời báo nhầm thêm **27** bản vá Correct.")
    st.caption("Đây là dự đoán đã lưu trên Kaggle. Tab Duyệt bản vá dùng checkpoint của lần chia ngày 17/12.")
    lookup(rows)
