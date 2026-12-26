"""RQ2.3, Small only. Results of the independent FT5 encoder comparison."""
import json
from zipfile import ZipFile

import altair as alt
import pandas as pd
import streamlit as st

from analysis_ui import compact_table, dec, label, pct
from engine import ROOT

ARCHIVE = ROOT / "experiments/rq23_encoders/results.zip"
ENCODERS = {"bert": "BERT", "codebert": "CodeBERT", "graphcodebert": "GraphCodeBERT"}
ENCODER_NAMES = tuple(ENCODERS.values())
ALL_ENCODERS = "So sánh 3 encoder (RQ2.3)"
METRICS = {"accuracy": "Accuracy", "precision_0": "Precision", "recall_0": "Recall",
           "f1_0": "F1", "macro_f1": "Macro-F1", "auc": "ROC-AUC"}
BUDGETS = (10, 50)
COLORS = ["#375bc2", "#00796b", "#a8472d"]


@st.cache_resource(show_spinner=False)
def encoder_tables():
    """Verify the archived data before exposing the results."""
    with ZipFile(ARCHIVE) as z:
        folds, history, oof, summary, paper = [
            pd.read_csv(z.open(name + ".csv"), float_precision="round_trip")
            for name in ("per_fold", "history", "oof_predictions", "mean_sd_pct", "table_ix")
        ]
        audit = json.load(z.open("audit.json"))
    groups = ["model", "fold"]
    keys = groups + ["budget"]
    expected = pd.MultiIndex.from_product([list(ENCODERS), range(1, 6), BUDGETS], names=keys)
    if (len(folds) != 30 or folds.duplicated(keys).any()
            or len(expected.difference(folds.set_index(keys).index))
            or len(history) != 750 or history.duplicated(groups + ["epoch"]).any()
            or not history.epoch.isin(range(1, 51)).all()
            or not history.groupby(groups).size().eq(50).all()):
        raise ValueError("RQ2.3 thiếu fold, ngân sách hoặc lịch sử 15 × 50 epoch.")
    configs = audit["configs"]
    common = ("data_sha256", "fold_sha", "head", "batch", "seed", "head_lr",
              "rate", "rates", "optimizer", "selection", "sources", "max_length")
    if set(configs) != set(ENCODERS) or any(
        c["protocol"] != "NT521-RQ23-paired-v2" or c["dataset"] != "small"
        or c["n"] != 1183 or c["rate"] != "ft5" or c["explicit_data_flow"]
        or c["rates"]["ft5"] != 5e-5
        or any(c[k] != configs["bert"][k] for k in common)
        for c in configs.values()
    ):
        raise ValueError("Các encoder không dùng chung protocol RQ2.3.")
    for budget in BUDGETS:
        chosen = (history[history.epoch <= budget]
                  .sort_values(["val_macro_f1", "val_bce", "epoch"], ascending=[False, True, True])
                  .drop_duplicates(groups).set_index(groups).epoch.sort_index())
        if not chosen.equals(folds[folds.budget == budget].set_index(groups).selected_epoch.sort_index()):
            raise ValueError("Checkpoint không khớp tiêu chí chọn trên validation.")
    if (len(oof) != 7098 or oof.id.nunique() != 1183
            or oof.duplicated(["model", "budget", "id"]).any()
            or not oof.score.between(0, 1).all()
            or not oof.prediction.eq(oof.score.ge(.5)).all()
            or not oof.label.isin([0, 1]).all()
            or not oof.groupby("id").size().eq(6).all()
            or not oof.groupby("id")[["label", "fold"]].nunique().eq(1).all().all()
            or not oof.groupby(["model", "budget"]).size().eq(1183).all()
            or not all(frame.dataset.eq("small").all() for frame in (folds, history, oof, paper))):
        raise ValueError("ID, nhãn, fold hoặc ngưỡng dự đoán RQ2.3 không nhất quán.")
    # Recompute the reported test scores independently from saved predictions.
    indexed = folds.set_index(keys)
    for key, g in oof.groupby(keys):
        r = indexed.loc[key]
        if not g.selected_epoch.eq(r.selected_epoch).all():
            raise ValueError("Epoch dự đoán không khớp checkpoint.")
        y, p = g.label, g.prediction
        tp = int(((y == 0) & (p == 0)).sum())
        tn = int(((y == 1) & (p == 1)).sum())
        fn = int(((y == 0) & (p == 1)).sum())
        fp = int(((y == 1) & (p == 0)).sum())
        n1, n0 = int(y.sum()), int((y == 0).sum())
        rank_sum = g.score.rank(method="average")[y == 1].sum()
        f1 = 2*tp / max(1, 2*tp+fp+fn)
        actual = {
            "accuracy": (tp+tn)/len(g), "precision_0": tp/max(1, tp+fp),
            "recall_0": tp/max(1, tp+fn), "f1_0": f1,
            "macro_f1": (f1+2*tn/max(1, 2*tn+fp+fn))/2,
            "auc": (rank_sum-n1*(n1+1)/2)/(n1*n0),
        }
        if any(abs(r[k]-value) > 1e-10 for k, value in actual.items()):
            raise ValueError(f"Metric không khớp với OOF ở {key}.")
    g = folds.groupby(["model", "budget"])[list(METRICS)]
    summary = summary.set_index(["model", "budget"]).sort_index()
    for suffix, calc in (("mean_pct", g.mean()), ("sd_pct", g.std())):
        for metric in METRICS:
            if not (summary[f"{metric}_{suffix}"]-100*calc[metric]).abs().lt(1e-9).all():
                raise ValueError("Bảng trung bình/SD không khớp từng fold.")
    return folds, history, oof, paper


@st.cache_resource(show_spinner=False)
def encoder_review_scores(budget):
    """Join the six out-of-fold result sets to the same Small patch IDs."""
    from review_data import reviews
    index = reviews("Small")
    rows = encoder_tables()[2]
    result = {}
    for row in rows[rows.budget == budget].itertuples(index=False):
        item = index.get(row.id)
        if item is None or item.fold != row.fold or item.example.label != row.label:
            raise ValueError(f"Khác nhãn hoặc fold của {row.id}.")
        result.setdefault(row.id, {})[ENCODERS[row.model]] = (row.score, row.selected_epoch)
    if result.keys() != index.keys() or any(len(v) != 3 for v in result.values()):
        raise ValueError("Thiếu dự đoán của RQ2.3.")
    return result


def signed(value):
    return f"{100*value:+.2f}".replace(".", ",")


def trace(frame, x, y, title, percent=True):
    data = frame[[x, y, "model"]].copy()
    data["Encoder"] = data.model.map(ENCODERS)
    chart = alt.Chart(data).mark_line(point=x == "fold").encode(
        x=alt.X(f"{x}:Q", title=x.title(), axis=alt.Axis(tickMinStep=1)),
        y=alt.Y(f"{y}:Q", title=title, scale=alt.Scale(zero=False),
                axis=alt.Axis(format=".1%" if percent else ".2f")),
        color=alt.Color("Encoder:N", scale=alt.Scale(domain=list(ENCODER_NAMES), range=COLORS),
                        legend=alt.Legend(title=None, orient="bottom")),
        tooltip=["Encoder:N", alt.Tooltip(f"{x}:Q"), alt.Tooltip(f"{y}:Q", format=".2%" if percent else ".3f")])
    st.altair_chart(chart.properties(height=230), use_container_width=True, theme=None)


def encoder_report():
    folds, history, oof, paper = encoder_tables()
    st.markdown("#### RQ2.3 · BERT, CodeBERT và GraphCodeBERT")
    st.caption("Small · 1.183 bản vá · 5-fold · FT 5e-5 · cùng head với BiLSTM. "
               "GraphCodeBERT chỉ dùng như encoder; không dựng Data Flow Graph tường minh.")
    st.info("Đây là lượt RQ2.3 riêng (NT521-RQ23-paired-v2); không thay thế kết quả BERT FT5 "
            "ở bảng 10 và 50 epoch vì khác phiên bản mã huấn luyện. Các so sánh encoder chỉ thực hiện trên Small.")
    budget = st.radio("Ngân sách huấn luyện", [50, 10], horizontal=True,
                      format_func=lambda n: f"{n} epoch", key="rq23_budget")
    current = folds[folds.budget == budget]
    group = current.groupby("model")[list(METRICS)]
    avg, sd = group.mean(), group.std()
    st.caption("Test trung bình ± độ lệch chuẩn mẫu qua 5 fold (%). P/R/F1 tính lớp Overfitting (0).")
    compact_table(["Encoder", *METRICS.values()], [
        [name, *[f"{dec(100*avg.loc[m,c],2)} ± {dec(100*sd.loc[m,c],2)}" for c in METRICS]]
        for m, name in ENCODERS.items()], ENCODERS[avg.f1_0.idxmax()])
    winner = avg.f1_0.idxmax()
    st.write(f"**{ENCODERS[winner]}** có F1 trung bình cao nhất ở ngân sách {budget} epoch: "
             f"**{pct(avg.loc[winner,'f1_0'])}**. Dòng tô màu xếp theo F1 Overfitting, không phải Macro-F1.")
    st.caption("Đây là thống kê mô tả, chưa kiểm định ý nghĩa thống kê. Chọn checkpoint theo Macro-F1 validation, "
               "BCE validation thấp hơn khi hòa, rồi epoch sớm hơn.")
    st.markdown("#### So sánh 10 và 50 epoch")
    means = folds.groupby(["model", "budget"])[list(METRICS)].mean()
    diff = means.xs(50, level="budget")-means.xs(10, level="budget")
    compact_table(["Encoder", "F1 · 10", "F1 · 50", "Δ F1", "Δ Accuracy", "Δ AUC"], [
        [name, *[pct(means.loc[(m,b),"f1_0"]) for b in BUDGETS],
         *[signed(diff.loc[m,c]) for c in ("f1_0","accuracy","auc")]]
        for m, name in ENCODERS.items()])
    st.caption("Δ tính bằng điểm phần trăm; hai mốc cùng một lượt train và cùng test fold.")
    metric = st.selectbox("Chỉ số so sánh", list(METRICS), index=3, format_func=METRICS.get, key="rq23_metric")
    chart_data = means.reset_index()
    chart_data["Encoder"] = chart_data.model.map(ENCODERS)
    chart_data["Ngân sách"] = chart_data.budget.astype(str) + " epoch"
    bars = alt.Chart(chart_data).mark_bar().encode(
        x=alt.X("Encoder:N", sort=list(ENCODER_NAMES), title=None),
        xOffset=alt.XOffset("Ngân sách:N", sort=["10 epoch","50 epoch"]),
        y=alt.Y(f"{metric}:Q", title=METRICS[metric], scale=alt.Scale(domain=[0,1]), axis=alt.Axis(format=".0%")),
        color=alt.Color("Ngân sách:N", scale=alt.Scale(domain=["10 epoch","50 epoch"], range=["#7592bd","#00796b"]),
                        legend=alt.Legend(title=None, orient="bottom")),
        tooltip=["Encoder:N","Ngân sách:N",alt.Tooltip(f"{metric}:Q",format=".2%")])
    st.altair_chart(bars.properties(height=230), use_container_width=True, theme=None)
    pivot = current.pivot(index="fold",columns="model",values=metric)
    comparisons = []
    for a,b in (("codebert","bert"),("graphcodebert","bert"),("graphcodebert","codebert")):
        delta = pivot[a]-pivot[b]
        comparisons.append([ENCODERS[a]+" − "+ENCODERS[b], signed(delta.mean()),
                            int((delta>0).sum()),int((delta==0).sum()),int((delta<0).sum())])
    compact_table(["So sánh cùng fold", "Δ (đpt)", "Thắng", "Hòa", "Thua"], comparisons)
    left,right=st.columns(2)
    with left:
        st.markdown("**Điểm test theo fold**")
        trace(current,"fold",metric,METRICS[metric])
    with right:
        curves={"val_macro_f1":"Macro-F1 validation","val_bce":"BCE validation","train_bce":"BCE train"}
        curve=st.selectbox("Lịch sử 50 epoch",list(curves),format_func=curves.get,key="rq23_curve")
        data=history.groupby(["model","epoch"],as_index=False)[curve].mean()
        trace(data,"epoch",curve,curves[curve],curve=="val_macro_f1")
    with st.expander("Đối chiếu Table IX của paper"):
        subset=paper.query("budget == @budget and metric == 'f1_0'").set_index("model")
        compact_table(["Encoder","F1 nhóm (%)","F1 paper (%)","Δ (đpt)"], [
            [name, dec(subset.loc[m,"team_pct"],2),dec(subset.loc[m,"paper_pct"],2),
             f"{subset.loc[m,'delta_pp']:+.2f}".replace(".",",")] for m,name in ENCODERS.items()])
        st.caption("Paper không công bố hai ngân sách riêng. Số tham chiếu giống nhau ở cả 10/50; "
                   "khác cách chia và cấu hình, chỉ đối chiếu mô tả.")
    with st.expander("Checkpoint đã chọn và tra cứu dự đoán"):
        epochs=folds.pivot(index="model",columns=["fold","budget"],values="selected_epoch")
        compact_table(["Mốc 10 → 50",*[f"Fold {i}" for i in range(1,6)]], [
            [name,*[f"{epochs.loc[m,(i,10)]} → {epochs.loc[m,(i,50)]}" for i in range(1,6)]]
            for m,name in ENCODERS.items()])
        a,b,c=st.columns(3)
        model=a.selectbox("Encoder",list(ENCODERS),format_func=ENCODERS.get,key="rq23_model")
        fold=b.selectbox("Fold",["Tất cả",1,2,3,4,5],key="rq23_fold")
        kind=c.selectbox("Kết quả",["Tất cả","Đúng","Bỏ sót","Báo nhầm"],key="rq23_kind")
        query=st.text_input("Tìm ID bản vá",key="rq23_id").strip().lower()
        rows=oof[(oof.budget==budget)&(oof.model==model)]
        if fold!="Tất cả":
            rows=rows[rows.fold==fold]
        if kind!="Tất cả":
            rows=rows[rows.label==rows.prediction] if kind=="Đúng" else rows[
                (rows.label!=rows.prediction)&(rows.label==int(kind=="Báo nhầm"))]
        rows=rows[rows.id.str.contains(query,regex=False)]
        st.caption(f"{len(rows):,} mẫu khớp bộ lọc".replace(",","."))
        view=rows[["id","fold","selected_epoch","label","prediction","score"]].copy()
        for col in ("label","prediction"):
            view[col]=view[col].map(label)
        view.columns=["ID","Fold","Epoch","Nhãn thật","Dự đoán","P(Correct)"]
        st.dataframe(view,hide_index=True,width="stretch",height=245)
        st.download_button("Tải kết quả đã lọc",rows.to_csv(index=False).encode("utf-8-sig"),
                           f"rq23_{model}_{budget}_filtered.csv","text/csv",on_click="ignore")
    st.download_button("Tải báo cáo RQ2.3 đầy đủ",ARCHIVE.read_bytes(),
                       "NT521_RQ23_small_ft5_10vs50.zip","application/zip",on_click="ignore")
