"""Paired NT521 run, 26/12. Both budgets use the same 50-epoch trajectory."""
from zipfile import ZipFile

import altair as alt
import pandas as pd
import streamlit as st

from analysis_ui import compact_table, dec, label, pct
from engine import ROOT

ARCHIVE = ROOT / "experiments/cv5_50e/results.zip"
NAMES = {"ft1": "Fine-tune 1e-5", "ft5": "Fine-tune 5e-5", "frozen": "Frozen"}
METRICS = {"accuracy": "Accuracy", "precision_0": "Precision", "recall_0": "Recall",
           "f1_0": "F1", "macro_f1": "Macro-F1", "auc": "ROC-AUC"}
COLORS = ["#00796b", "#a8472d", "#375bc2"]
BUDGETS = {"50 epoch": 50, "10 epoch": 10, "Bản 24/12": None}


@st.cache_resource(show_spinner=False)
def tables():
    """Read only. Check identities, coverage and validation selection before displaying."""
    with ZipFile(ARCHIVE) as archive:
        folds, history, oof = [
            pd.read_csv(archive.open(name + ".csv"), float_precision="round_trip")
            for name in ("per_fold", "history", "oof_predictions")
        ]
    group = ["dataset", "model", "fold"]
    keys = group + ["budget"]
    expected = pd.MultiIndex.from_product(
        [["small", "large"], NAMES, range(1, 6), [10, 50]], names=keys)
    if len(folds) != 60 or len(expected.difference(folds.set_index(keys).index)):
        raise ValueError("Thiếu kết quả 5 fold ở mốc 10 hoặc 50 epoch.")
    if (len(history) != 1500 or history.duplicated(group + ["epoch"]).any()
            or not history.epoch.isin(range(1, 51)).all()
            or not history.groupby(group).size().eq(50).all()):
        raise ValueError("Lịch sử huấn luyện không đủ 30 lượt × 50 epoch.")
    for budget in (10, 50):
        chosen = (history[history.epoch <= budget]
                  .sort_values(["val_macro_f1", "val_bce", "epoch"], ascending=[False, True, True])
                  .drop_duplicates(group).set_index(group).epoch.sort_index())
        recorded = folds[folds.budget == budget].set_index(group).selected_epoch.sort_index()
        if not chosen.equals(recorded):
            raise ValueError("Checkpoint không khớp tiêu chí chọn trên validation.")
    if (oof.duplicated(["dataset", "model", "budget", "id"]).any()
            or not oof.score.between(0, 1).all()
            or not oof.prediction.eq(oof.score.ge(.5)).all()
            or not oof.label.isin([0, 1]).all()
            or not oof.groupby("id").size().eq(6).all()
            or not oof.groupby("id")[["label", "fold", "dataset"]].nunique().eq(1).all().all()
            or oof.groupby("dataset").id.nunique().to_dict() != {"small": 1183, "large": 9939}):
        raise ValueError("ID, nhãn, fold hoặc ngưỡng dự đoán không nhất quán.")
    counts = oof.groupby(keys + ["selected_epoch"]).size().sort_index()
    if not counts.equals(folds.set_index(keys + ["selected_epoch"]).n.sort_index()):
        raise ValueError("Dự đoán không khớp số mẫu hoặc epoch của từng fold.")
    return folds, history, oof


@st.cache_resource(show_spinner=False)
def review_scores(dataset, budget):
    """Index only the three neural models. TF-IDF remains the archived baseline."""
    from review_data import reviews
    index = reviews(dataset)
    oof = tables()[2]
    rows = oof[(oof.dataset == dataset.lower()) & (oof.budget == budget)]
    scores = {}
    for row in rows.itertuples(index=False):
        item = index.get(row.id)
        if item is None or item.fold != row.fold or item.example.label != row.label:
            raise ValueError(f"Khác nhãn hoặc fold của {row.id}.")
        scores.setdefault(row.id, {})[NAMES[row.model]] = (row.score, row.selected_epoch)
    if scores.keys() != index.keys() or any(len(v) != 3 for v in scores.values()):
        raise ValueError("Thiếu điểm dự đoán của thí nghiệm 26/12.")
    return scores


def signed(value):
    return f"{100*value:+.2f}".replace(".", ",")


def plot(frame, x, y, title, percent=True):
    points = frame[[x, y, "model"]].copy()
    points["Mô hình"] = points.model.map(NAMES)
    fmt = ".2%" if percent else ".3f"
    line = alt.Chart(points).mark_line(point=x == "fold", strokeWidth=2.3).encode(
        x=alt.X(f"{x}:Q", title=x.title(), axis=alt.Axis(tickMinStep=1)),
        y=alt.Y(f"{y}:Q", title=title, scale=alt.Scale(zero=False),
                axis=alt.Axis(format=".1%" if percent else ".2f")),
        color=alt.Color("Mô hình:N", scale=alt.Scale(domain=list(NAMES.values()), range=COLORS),
                        legend=alt.Legend(title=None, orient="bottom", columns=3)),
        tooltip=["Mô hình:N", alt.Tooltip(f"{x}:Q", title=x.title()),
                 alt.Tooltip(f"{y}:Q", title=title, format=fmt)])
    st.altair_chart(line.properties(height=210), use_container_width=True, theme=None)


def paired_report():
    folds, history, oof = tables()
    a, b = st.columns([1.5, 1])
    dataset = a.radio("Dữ liệu", ["small", "large"], horizontal=True, key="paired_data",
                      format_func={"small": "Small · 1.183", "large": "Large Public · 9.939"}.get)
    budget = b.radio("Ngân sách huấn luyện", [50, 10], format_func=lambda n: f"{n} epoch",
                     horizontal=True, key="paired_budget")
    both = folds[folds.dataset == dataset]
    current = both[both.budget == budget]
    cols = list(METRICS)
    group = current.groupby("model")[cols]
    avg, sd = group.mean(), group.std()
    st.markdown(f"#### {dataset.title()} · Kết quả kiểm thử ở ngân sách {budget} epoch")
    st.caption("Trung bình ± độ lệch chuẩn mẫu qua 5 fold (%) · Precision, Recall và F1 tính cho Overfitting (0).")
    compact_table(["Mô hình", *METRICS.values()], [
        [name, *[f"{dec(100*avg.loc[m,c],2)} ± {dec(100*sd.loc[m,c],2)}" for c in cols]]
        for m, name in NAMES.items()], NAMES[avg.f1_0.idxmax()])
    pivot = current.pivot(index="fold", columns="model", values="f1_0")
    gain = pivot.ft1 - pivot.ft5
    st.write(f"**F1 của 1e-5 so với 5e-5** đạt {signed(gain.mean())} điểm phần trăm. "
             f"Fine-tune 1e-5 cao hơn ở {int((gain > 0).sum())}/5 fold, "
             f"và cao hơn Frozen ở {int((pivot.ft1 > pivot.frozen).sum())}/5 fold.")
    st.caption("Dòng tô màu có F1 trung bình cao nhất. Hai mức learning rate áp dụng cho BERT. "
               "BiLSTM và lớp tuyến tính giữ 5e-5. Mỗi fold chọn checkpoint theo Macro-F1 validation "
               "cao nhất trong khoảng 1–10 hoặc 1–50, sau đó ưu tiên BCE thấp hơn và epoch sớm hơn.")
    if dataset == "large":
        st.caption("Large Public chỉ gồm 9.939 mẫu trong khi bài báo dùng 49.694 mẫu.")
    st.markdown("#### Thay đổi từ 10 lên 50 epoch")
    means = both.groupby(["model", "budget"])[cols].mean()
    diff = means.xs(50, level="budget") - means.xs(10, level="budget")
    compact_table(["Mô hình", "F1 · 10", "F1 · 50", "Δ F1", "Δ Accuracy", "Δ Recall", "Δ ROC-AUC"],
                  [[name, *[pct(means.loc[(m, b), "f1_0"]) for b in (10, 50)],
                    *[signed(diff.loc[m, c]) for c in ("f1_0", "accuracy", "recall_0", "auc")]]
                   for m, name in NAMES.items()])
    st.caption("Δ = điểm ở mốc 50 trừ mốc 10, tính theo điểm phần trăm trên cùng 5 fold. "
               "Hai mốc dùng chung một lượt huấn luyện cho mỗi fold.")
    left, right = st.columns(2, gap="large")
    with left:
        metric = st.selectbox("Điểm kiểm thử theo fold", cols, index=3,
                              format_func=METRICS.get, key="paired_metric")
        plot(current, "fold", metric, METRICS[metric])
    with right:
        curves = {"val_macro_f1": "Macro-F1 validation", "val_bce": "BCE validation", "train_bce": "BCE train"}
        curve = st.selectbox("Lịch sử 50 epoch · trung bình 5 fold", list(curves),
                             format_func=curves.get, key="paired_curve")
        trace = history[history.dataset == dataset].groupby(["model", "epoch"], as_index=False)[curve].mean()
        plot(trace, "epoch", curve, curves[curve], curve == "val_macro_f1")
    with st.expander("Epoch đã chọn và số lỗi kiểm thử"):
        epochs = both.pivot(index="model", columns=["fold", "budget"], values="selected_epoch")
        compact_table(["Mốc 10 → 50", *[f"Fold {i}" for i in range(1, 6)]], [
            [name, *[f"{epochs.loc[m,(i,10)]} → {epochs.loc[m,(i,50)]}" for i in range(1, 6)]]
            for m, name in NAMES.items()])
        st.caption("Nếu hai mốc chọn cùng epoch trong một fold, điểm kiểm thử của fold đó giống nhau.")
        totals = current.groupby("model")[["TP", "FN", "FP", "TN"]].sum()
        compact_table([f"{budget} epoch", "Đúng", "Bỏ sót (FN)", "Báo nhầm (FP)", "Tổng lỗi"],
                      [[name, r.TP + r.TN, r.FN, r.FP, r.FN + r.FP] for m, name in NAMES.items()
                       for r in [totals.loc[m]]])
    with st.expander("Tra cứu dự đoán theo ID, fold và loại lỗi"):
        a, b, c = st.columns(3)
        model = a.selectbox("Mô hình", list(NAMES), format_func=NAMES.get, key="paired_model")
        fold = b.selectbox("Fold", ["Tất cả", 1, 2, 3, 4, 5], key="paired_fold")
        kind = c.selectbox("Kết quả", ["Tất cả", "Bỏ sót", "Báo nhầm", "Đúng"], key="paired_kind")
        query = st.text_input("Tìm ID", key="paired_id").strip().lower()
        rows = oof[(oof.dataset == dataset) & (oof.budget == budget) & (oof.model == model)]
        if fold != "Tất cả":
            rows = rows[rows.fold == fold]
        if kind != "Tất cả":
            rows = rows[rows.label == rows.prediction] if kind == "Đúng" else rows[
                (rows.label != rows.prediction) & (rows.label == int(kind == "Báo nhầm"))]
        rows = rows[rows.id.str.contains(query, regex=False)]
        st.caption(f"{len(rows):,} mẫu khớp bộ lọc".replace(",", "."))
        if not rows.empty:
            view = rows[["id", "fold", "selected_epoch", "label", "prediction", "score"]].copy()
            for col in ("label", "prediction"):
                view[col] = view[col].map(label)
            view.columns = ["ID", "Fold", "Epoch", "Nhãn thật", "Dự đoán", "P(Correct)"]
            st.dataframe(view, hide_index=True, width="stretch", height=245)
            st.download_button("Tải các mẫu đã lọc", rows.to_csv(index=False).encode("utf-8-sig"),
                               f"{dataset}_{model}_{budget}_filtered.csv", "text/csv", on_click="ignore")
    st.download_button("Tải kết quả 5-fold · cả hai bộ dữ liệu", ARCHIVE.read_bytes(),
                       "NT521_10_50_epoch.zip", "application/zip", on_click="ignore")
