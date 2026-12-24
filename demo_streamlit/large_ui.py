"""Read-only Large evaluation, independent of the live Small checkpoints."""
import altair as alt
import pandas as pd
import streamlit as st

from analysis_ui import compact_table, dec, label, pct
from cv5_ui import HEADERS, NAMES, verified_report
from experiments.large.data import load_examples
from experiments.large.verify_report import MODELS, RUN, SLICES, load_report, read, rows
from experiments.week_1_2.metrics import evaluate

NAMES_LARGE = {m: NAMES["tfidf" if m == "tfidf-cpu" else m] for m in MODELS}
NOTES = {
    "large-05329": "Khi gặp EOF, mã bỏ lời gọi addParserWarning nhưng vẫn trả false. "
                   "Cần kiểm tra cả cảnh báo được phát ra, ngoài giá trị trả về.",
    "large-06863": "start không còn gọi init trước super.start(ctx). Cần kiểm tra trạng thái "
                   "mà init thiết lập trước khi kết luận về hành vi lúc khởi động.",
    "large-09937": "Hai vế đầu vào giống hệt nhau và đều chứa dấu của bản diff. "
                   "Không thể suy ra thay đổi chỉ bằng so sánh hai chuỗi. Cần đối chiếu nguồn gốc.",
}


@st.cache_data(show_spinner=False)
def results():
    metrics, test, groups = load_report()
    return metrics, pd.DataFrame(test).set_index("id"), pd.DataFrame(groups)


@st.cache_resource(show_spinner=False)
def test_sources():
    examples = load_examples()
    return {i: (examples[i].buggy, examples[i].fixed) for i in results()[1].index}


def compare_datasets():
    """Pool the five Small holdout folds by ID instead of averaging percentages."""
    _, _, oof, _ = verified_report()
    large = results()[0]["test"]
    table = []
    for m, name in NAMES_LARGE.items():
        batch = [r for r in oof if r["model"] == ("tfidf" if m == "tfidf-cpu" else m)]
        small = evaluate([int(r["label"]) for r in batch],
                         [r["p_correct"] for r in batch], positive_label=0)
        table.append([name, *[pct(d[k]) for k in ("accuracy", "recall", "f1") for d in (small, large[m])]])
    st.markdown("#### Small và Large · ba cấu hình gốc")
    st.caption("Fine-tune ở đây dùng BERT 5e-5. Small gộp 1.183 dự đoán ngoài tập huấn luyện của 5 fold cho mỗi mô hình. "
               "Large dùng 1.491 mẫu test cố định. Chênh lệch điểm còn phụ thuộc nguồn và cách chia dữ liệu.")
    compact_table(["Mô hình", "Acc · Small", "Acc · Large", "Recall · Small", "Recall · Large",
                   "F1 · Small", "F1 · Large"], table)


def eda_slices():
    _, test, groups = results()
    st.markdown("#### Large · kết quả trên các nhóm đã xác định trước")
    opts = {"accuracy": "Accuracy", "f1": "F1 Overfitting", "recall": "Recall Overfitting",
            "fn": "FN · Bỏ sót", "fp": "FP · Báo nhầm"}
    metric = st.selectbox("Chỉ số theo nhóm", list(opts), format_func=opts.get, key="large_metric")
    table = []
    for key, title in SLICES.items():
        group = groups[groups.subset == key].set_index("model")
        values = [group.at[m, metric] for m in MODELS]
        display = [int(x) if metric in ("fn", "fp") else pct(x) for x in values]
        table.append([title, int(group.n.iloc[0]), *display])
    compact_table(["Nhóm", "Số mẫu", *NAMES_LARGE.values()], table, highlight=SLICES["against_rule"])
    st.write("Khi quy tắc độ dài sai, Frozen đúng **235/250** và Fine-tune đúng **234/250**. "
             "Frozen bỏ sót 7 bản vá sai và báo nhầm 8 bản vá đúng. Fine-tune lần lượt là 15 và 1.")
    st.caption("Nhóm vượt 512 token tính trên ít nhất một vế. Các nhóm có thể giao nhau. "
               "Bộ test chính vẫn gồm đủ 1.491 mẫu. Không dùng các nhóm này để chọn checkpoint.")
    for col, subset in zip(st.columns(2), ("all", "against_rule")):
        batch = test if subset == "all" else test[test.against_rule]
        col.download_button(f"CSV ba mô hình · {len(batch)} mẫu", batch.to_csv().encode("utf-8-sig"),
                            f"NT521_Large_{len(batch)}_scores.csv", "text/csv", on_click="ignore",
                            width="stretch")


def validation_chart():
    history = pd.DataFrame(rows(RUN / "history.csv"))
    selected = read(RUN / "selection.json")
    history["Chọn"] = [int(r.epoch) == selected[r.model]["epoch"] for r in history.itertuples()]
    history["Mô hình"] = history.model.map(NAMES_LARGE)
    series = alt.Chart(history).encode(
        x=alt.X("epoch:O", title="Epoch", axis=alt.Axis(labelAngle=0), sort=list(range(1, 11))),
        y=alt.Y("macro_f1:Q", title="Macro-F1 validation", scale=alt.Scale(zero=False), axis=alt.Axis(format=".0%")),
        color=alt.Color("Mô hình:N", scale=alt.Scale(range=["#087866", "#375bc2"]),
                        legend=alt.Legend(title=None, orient="bottom")),
        tooltip=["Mô hình:N", "epoch:O", alt.Tooltip("macro_f1:Q", format=".3%"),
                 alt.Tooltip("validation_bce:Q", format=".4f"), "Chọn:N"])
    chart = series.mark_line(point=True) + series.transform_filter(alt.datum["Chọn"]).mark_circle(size=170)
    st.altair_chart(chart.properties(height=205), use_container_width=True, theme=None)
    st.caption("Chấm lớn đánh dấu epoch có Macro-F1 validation cao nhất. Nếu bằng nhau, "
               "ưu tiên BCE thấp rồi đến epoch sớm. Cả hai đã chạy đủ 10 epoch.")


def lookup(test):
    st.markdown("#### Tra cứu bản vá Large")
    left, mid, right = st.columns([1.25, 1.6, 1])
    subset = left.selectbox("Nhóm test", list(SLICES), format_func=SLICES.get, key="lg_subset")
    modes = ["Cả ba cùng sai", "Tất cả", "Ít nhất một mô hình sai"]
    filters = {f"{name} · {kind}": (m, y) for m, name in NAMES_LARGE.items()
               for kind, y in [("FN", 0), ("FP", 1)]}
    mode = mid.selectbox("Lọc kết quả", [*modes, *filters], key="lg_mode")
    query = right.text_input("Tìm ID trong bộ lọc", placeholder="Ví dụ 05329", key="lg_query").strip().lower()
    batch = test if subset == "all" else test[test[subset]]
    if mode == modes[0]:
        batch = batch[batch.n_errors == 3]
    elif mode == modes[2]:
        batch = batch[batch.n_errors > 0]
    elif mode in filters:
        m, y = filters[mode]
        batch = batch[(batch.label == y) & (batch[m].ge(.5) != y)]
    batch = batch[batch.index.str.contains(query, regex=False)]
    if batch.empty:
        st.info("Không có mẫu khớp. Chọn Tất cả hoặc xóa ID để mở rộng tìm kiếm.")
        return
    i = st.selectbox(f"{len(batch)} mẫu khớp bộ lọc", batch.index.tolist(), key="lg_id")
    r = batch.loc[i]
    st.caption(f"Nhãn gốc · {label(r.label)}   |   Token BERT trước → sau · "
               f"{r.before_tokens} → {r.after_tokens}   |   {r.group_id}")
    compact_table(["Mô hình", "P(Correct)", "Dự đoán", "Kết quả"],
                  [[name, dec(r[m], 6), label(int(r[m] >= .5)),
                    "Đúng" if (r[m] >= .5) == r.label else ("FN" if r.label == 0 else "FP")]
                   for m, name in NAMES_LARGE.items()])
    if i in NOTES:
        st.write(NOTES[i])
    with st.expander("Hai đoạn mã gốc trong dữ liệu Large"):
        for col, title, code in zip(st.columns(2), ("Trước", "Sau"), test_sources()[i]):
            col.caption(title)
            col.code(code, language="java", wrap_lines=True, height=225)
    with st.expander("Bảng điểm đã lọc"):
        st.dataframe(batch[["label", *MODELS, "n_errors"]].rename(columns=NAMES_LARGE).reset_index(),
                     hide_index=True, width="stretch")
        st.download_button("Tải các mẫu đã lọc", batch.to_csv().encode("utf-8-sig"),
                           "NT521_Large_filtered.csv", "text/csv", on_click="ignore")


def large_view():
    metrics, test, _ = results()
    st.markdown("#### Large công khai · 9.939 bản vá")
    st.caption("6.957 train · 1.491 validation · 1.491 test · Seed 42 · Overfitting (0) là lớp dương. "
               "Kết quả đã lưu trên Kaggle. Duyệt bản vá trực tiếp vẫn dùng checkpoint Small ngày 17/12.")
    part = st.radio("Tập đánh giá", ["test", "val"], key="lg_part", horizontal=True,
                    format_func={"test": "Test", "val": "Validation"}.get)
    table = []
    for m, name in NAMES_LARGE.items():
        s = metrics[part][m]
        (tp, fn), (fp, tn) = s["confusion_matrix"]
        table.append([name, tp + tn, *[pct(s[k]) for k in HEADERS], fn, fp])
    compact_table(["Mô hình", "Đúng", *HEADERS.values(), "FN", "FP"], table, highlight=NAMES_LARGE["frozen"])
    if part == "test":
        st.write("**Frozen** đúng 1.472/1.491 mẫu, hơn TF-IDF 87 mẫu và Fine-tune 51 mẫu. "
                 "**Fine-tune** chỉ báo nhầm 3 mẫu nhưng bỏ sót 67 bản vá Overfitting.")
    else:
        st.write("Macro-F1 validation cao nhất ở **epoch 10** của Frozen và **epoch 1** của Fine-tune.")
    st.caption("FN là bỏ sót, FP là báo nhầm. Ngưỡng P(Correct) bằng 0,5. ROC-AUC hiển thị theo %.")
    with st.expander("Chọn checkpoint trên validation · 10 epoch"):
        validation_chart()
    with st.expander("Ma trận nhầm lẫn trên test"):
        st.image(str(RUN / "test_confusion.png"), width="stretch")
    for col, name, title in zip(st.columns(3), ["comparison", "predictions", "test_errors"],
                                ["Bảng so sánh", "8.946 dự đoán", "195 lượt dự đoán sai"]):
        col.download_button(title, (RUN / (name + ".csv")).read_bytes(), f"NT521_Large_{name}.csv",
                            "text/csv", width="stretch", on_click="ignore")
    st.caption("Phần tra cứu luôn dùng test. Trong 164 ID có lỗi, 3 ID bị cả ba mô hình cùng bỏ sót.")
    lookup(test)
