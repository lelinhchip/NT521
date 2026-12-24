"""Saved Small OOF errors and descriptive EDA. No checkpoint or inference."""
import json
from zipfile import ZipFile

import altair as alt
import pandas as pd
import streamlit as st

from analysis_ui import compact_table, dec, label, pct
from cv5_ui import NAMES, CV_NAMES, NEW, four_models, verified_report
from experiments.small_cv5.learning_rate import CASES
from engine import ROOT
from experiments.small_cv5.verify import FOLDS, require

BASE = ROOT / "experiments" / "error_analysis_cv5"
BUNDLE = BASE / "NT521_Du_lieu_va_kiem_chung.zip"
PDF = BASE / "NT521_Phan_tich_152_loi_va_EDA.pdf"
CSV = BASE / "NT521_152.csv"
ALL = "Tất cả"
FLAGS = {ALL: None, "1e-5 sửa đúng": "fixed", "1e-5 vẫn sai": "still_wrong", "12 mẫu chuyên sâu": "pick", "Có cặp đảo chiều": "reverse",
         "Vượt 512 token": "trunc", "Quy tắc độ dài sai": "contra", "Sát ngưỡng": "near"}


def count(value):
    return f"{int(value):,}".replace(",", ".")


@st.cache_data(show_spinner=False)
def load_errors():
    """Join the annotations by ID, checking each label, score and fold against OOF."""
    _, _, rows, _ = verified_report()
    data = pd.DataFrame(rows)
    oof = data.pivot(index="id", columns="model", values="p_correct").astype(float)
    labels = data.drop_duplicates("id").set_index("id")
    wrong = oof.ge(.5).ne(labels.label.astype(int), axis=0).all(axis=1)
    errors = pd.read_csv(CSV, index_col="id", keep_default_na=False)
    cases = json.loads((BASE / "cases.json").read_text(encoding="utf-8"))
    require(errors.index.is_unique and set(errors.index) == set(oof.index[wrong]),
            "Danh sách lỗi chung không khớp 5-fold.")
    require(set(errors.index[errors.pick]) == set(cases), "Sai danh sách ca chuyên sâu.")
    actual = labels.loc[errors.index]
    require((errors.fold == actual.fold).all() and (errors.group_id == actual.group_id).all()
            and (errors.label == actual.label.astype(int)).all()
            and (errors.error == errors.label.map({0: "FN", 1: "FP"})).all(), "Sai nhãn hoặc fold.")
    for model in NAMES:
        require((errors[model] - oof.loc[errors.index, model]).abs().max() < 1e-8,
                f"Điểm {model} không khớp.")
    new = pd.DataFrame(four_models()[2])
    errors[NEW] = new[new.model == NEW].set_index("id").p_correct.astype(float)
    require(errors[NEW].notna().all(), "Thiếu điểm 1e-5")
    errors["fixed"] = errors[NEW].ge(.5).eq(errors.label)
    errors["still_wrong"] = ~errors.fixed
    with ZipFile(BUNDLE) as archive:
        small = json.loads(archive.read("sm.json"))
    code = {i: (small[i]["before"], small[i]["after"], small[i]["delta"]) for i in errors.index}
    return errors, cases, code


def downloads():
    with ZipFile(BUNDLE) as archive:
        html = archive.read("NT521_152.html")
    a, b, c = st.columns(3)
    for col, title, content, name, mime in [
        (a, "Báo cáo PDF", PDF.read_bytes(), PDF.name, "application/pdf"),
        (b, "CSV đủ 152 mẫu", CSV.read_bytes(), CSV.name, "text/csv"),
        (c, "Tra cứu ngoại tuyến", html, "NT521_152.html", "text/html"),
    ]:
        col.download_button(title, content, name, mime, on_click="ignore", width="stretch")


def detail(i, r, case, code):
    st.markdown(f"#### {i} · {r.title or r.op}")
    st.caption(f"{r.fold} · {r.group_id} · {r.error} · Nhãn {label(r.label)} "
               f"· Ba cấu hình cũ dự đoán {label(1 - r.label)}")
    compact_table(["Điểm", *CV_NAMES.values()], [["P(Correct)", *[dec(r[m]) for m in CV_NAMES]]])
    st.write("Fine-tune 1e-5 dự đoán **" + label(r[NEW] >= .5) + "** · " +
             ("Đã sửa đúng" if r.fixed else "Vẫn sai"))
    if case:
        topic, _, before, after, test, note = case
        left, right = st.columns(2)
        for col, title, snippet in [(left, "Trước", before), (right, "Sau", after)]:
            col.caption(title + " · biểu thức rút gọn")
            col.code(snippet, language="java", wrap_lines=True)
        st.markdown(f"**{topic}**")
        st.write(test)
        st.write(note)
        with st.expander("Xem đầu ra Java · trước → sau"):
            checks = (BASE / "Check12.txt").read_text(encoding="utf-8").splitlines()
            st.code("\n".join(x for x in checks if x.startswith(i + " | ")), wrap_lines=True)
            st.caption("PASS xác nhận hành vi của đoạn mô phỏng. Cần bộ kiểm thử dự án để kiểm chứng toàn bộ bản vá.")
    if r.reverse:
        st.info("Small có mã đảo chiều ở " + r.reverse_info + ". Giữ nguyên nhãn gốc khi tính điểm.")
    with st.expander("Mã gốc và thay đổi từ vựng", expanded=not case):
        st.caption(f"{r.op} · {r.ta} → {r.tb} token BERT · ∅ biểu thị phần trống.")
        st.code(code[2], language=None, wrap_lines=True)
        for col, title, snippet in zip(st.columns(2), ("Trước", "Sau"), code[:2]):
            col.caption(title)
            col.code(snippet, language="java", wrap_lines=True, height=240)


def common_errors():
    errors, cases, code = load_errors()
    st.markdown("#### 152 lỗi chung trên Small · 5-fold")
    st.caption("TF-IDF, Frozen và Fine-tune 5e-5 cùng sai trên 152/1.183 mẫu (12,85%). "
               "P(Correct) từ 0,5 trở lên được dự đoán là Correct. Điểm này thuộc lần chạy 5-fold.")
    compact_table(["Phạm vi", "Báo nhầm (FP)", "Bỏ sót (FN)", "Nhóm mã", "Vượt 512 token"],
                  [["Toàn bộ 152 lỗi", "94 / 535 Correct", "58 / 648 Overfitting",
                    errors.group_id.nunique(), int(errors.trunc.sum())]])
    st.write("Trong 152 lỗi gốc, **13 mẫu** được Fine-tune 1e-5 sửa đúng, **139 mẫu** cả bốn cấu hình cùng sai. "
             "Nếu thay bản 5e-5 bằng 1e-5 trong bộ ba, có 176 lỗi chung, gồm 139 mẫu này và 37 mẫu khác.")
    st.download_button("Tải đối chiếu 152 mẫu với bản 1e-5", CASES.read_bytes(), CASES.name,
                       "text/csv", on_click="ignore")
    a, b, c, d = st.columns([1.5, 1.25, 1, 1.4])
    flag = a.selectbox("Đặc điểm", list(FLAGS), key="err_flag")
    kind = b.selectbox("Hướng sai", [ALL, "FP · Báo nhầm", "FN · Bỏ sót"], key="err_kind")
    fold = c.selectbox("Fold", [ALL, *FOLDS], key="err_fold")
    edit = d.selectbox("Kiểu sửa", [ALL, *sorted(errors.op.unique())], key="err_op")
    if flag == "Quy tắc độ dài sai":
        st.caption("Trên Small, quy tắc dự đoán Correct khi mã sau ngắn hơn, Overfitting trong các trường hợp khác.")
    elif flag == "Sát ngưỡng":
        st.caption("Có ít nhất một điểm cách 0,5 dưới 0,05.")
    field = FLAGS[flag]
    rows = errors if not field else errors[errors[field].astype(bool)]
    for column, value in (("error", kind.split()[0] if kind != ALL else ALL), ("fold", fold), ("op", edit)):
        if value != ALL:
            rows = rows[rows[column] == value]
    a, b = st.columns([1, 2.5])
    query = a.text_input("Tìm ID", placeholder="Ví dụ 00732", key="err_id").lower().strip()
    rows = rows[rows.index.str.contains(query, regex=False)]
    if rows.empty:
        b.info("Không có mẫu khớp. Xóa ID hoặc đổi bộ lọc.")
    else:
        ids = [i for i in cases if i in rows.index] + sorted(set(rows.index) - set(cases))
        i = b.selectbox("Chọn bản vá · ★ có kiểm thử Java", ids, key="err_case",
                        format_func=lambda k: k + ("  ★  " + cases[k][1] if k in cases else " · " + rows.at[k, "op"]))
        detail(i, rows.loc[i], cases.get(i), code[i])
        with st.expander(f"Bảng đã lọc · {len(rows)} mẫu · {rows.group_id.nunique()} nhóm"):
            table = rows[["fold", "error", "group_id", "op", *CV_NAMES]].rename(columns=CV_NAMES)
            st.dataframe(table.reset_index(), hide_index=True, width="stretch")
    downloads()


@st.cache_data(show_spinner=False)
def profiles():
    with ZipFile(BUNDLE) as archive:
        small, large = [pd.DataFrame.from_dict(json.loads(archive.read(name)), orient="index")
                        for name in ("sm.json", "lg.json")]
        with archive.open("control_predictions.csv") as f:
            control = pd.read_csv(f, index_col="id")
    test = large[large.part == "test"]
    saved = pd.read_csv(ROOT / "experiments/large/results/baseline_predictions.csv")
    baseline = saved[saved.split == "test"].set_index("id")
    require(test.index.is_unique and baseline.index.is_unique and set(test.index) == set(baseline.index)
            and (test.tfidf - baseline.score).abs().max() < 1e-10
            and (test.label == baseline.loc[test.index, "label"]).all(), "Sai tập test Large.")
    scores = []
    for name, part in (("Small · gộp 5 fold", small), ("Large · test cố định", test)):
        rule = control.loc[part.index, "length_prediction"]
        correct = part.tfidf.ge(.5) == part.label
        against = rule != part.label
        scores.append([name, count(len(part)), pct((~against).mean()), pct(correct.mean()),
                       f"{correct[against].sum()}/{against.sum()}"])
    return small, large, scores


def dataset_comparison():
    small, large, scores = profiles()
    st.markdown("#### EDA · Small và Large công khai")
    st.caption("Thống kê trên toàn bộ dữ liệu. Tệp Large công khai có 9.939 mẫu. "
               "Bài báo ghi 49.694 mẫu cho Large ở Bảng 2.")
    left, right = st.columns(2, gap="large")
    with left:
        def summary(d):
            return [count(len(d)), count((d.label == 0).sum()), count(d.label.sum()),
                    f"{count(d.ta.median())} → {count(d.tb.median())}",
                    f"{count(d.trunc.sum())} · {pct(d.trunc.mean())}",
                    f"{count(d.same.sum())} · {pct(d.same.mean())}"]
        compact_table(["Đặc điểm", "Small", "Large"], list(zip(
            ["Số bản vá", "Overfitting", "Correct", "Trung vị token trước → sau",
             "Vượt 512 token", "Hai vế giống nhau"], summary(small), summary(large))))
    with right:
        options = {"Mã sau ngắn hơn": "smaller", "Vượt 512 token": "trunc", "Hai vế giống nhau": "same"}
        key = st.selectbox("Tỷ lệ theo nhãn thật", list(options), key="eda_stat")
        points = []
        for name, d in (("Small", small), ("Large", large)):
            for y, group in d.groupby("label"):
                x = group[options[key]]
                points.append({"Bộ": name, "Nhãn": label(y), "Tỷ lệ": x.mean(), "Số mẫu": int(x.sum()), "Tổng": len(x)})
        bars = alt.Chart(pd.DataFrame(points)).mark_bar().encode(
            x=alt.X("Bộ:N", sort=["Small", "Large"], axis=alt.Axis(labelAngle=0, title=None)),
            xOffset="Nhãn:N", y=alt.Y("Tỷ lệ:Q", axis=alt.Axis(format=".0%", title=None),
                                      scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("Nhãn:N", scale=alt.Scale(domain=["Correct", "Overfitting"],
                            range=["#087866", "#bf6417"]), legend=alt.Legend(title=None, orient="bottom")),
            tooltip=["Bộ:N", "Nhãn:N", "Số mẫu:Q", "Tổng:Q", alt.Tooltip("Tỷ lệ:Q", format=".2%")])
        st.altair_chart(bars.properties(height=165), use_container_width=True, theme=None)
        st.caption(" · ".join(f"{p['Bộ']} {p['Nhãn']} {pct(p['Tỷ lệ'])}" for p in points))
    from large_ui import eda_slices
    eda_slices()
    st.markdown("#### Độ chính xác khi chỉ xét mã sau có ngắn hơn hay không")
    st.write("Mỗi tập train quyết định nhãn đa số cho hai nhóm. Nếu mã ngắn đi, quy tắc chọn "
             "**Correct trên Small** và **Overfitting trên Large**. Nếu không, quy tắc chọn nhãn còn lại.")
    compact_table(["Đánh giá", "Số mẫu", "Chỉ độ dài", "TF-IDF", "TF-IDF đúng khi quy tắc sai"], scores)
    st.caption("118/152 lỗi chung trên Small nằm trong nhóm quy tắc dự đoán sai. Đây là liên hệ thống kê. "
               "Hai cách chia khác nhau nên không thể quy chênh lệch điểm cho kích thước dữ liệu.")
    st.write("**Dữ liệu đối chứng ban đầu** · 6.957 train, 1.491 validation và 1.491 test. "
             "Tập 250 mẫu chỉ dùng để phân tích sau khi chốt mô hình.")
    with ZipFile(BUNDLE) as archive:
        for col, n in zip(st.columns(2), (1491, 250)):
            name = f"Large_test_{n}.csv"
            col.download_button(f"Tải CSV · {count(n)} mẫu Large", archive.read(name), name,
                                "text/csv", on_click="ignore", width="stretch")
    st.download_button("Báo cáo phân tích và EDA", PDF.read_bytes(), PDF.name, "application/pdf", on_click="ignore")
