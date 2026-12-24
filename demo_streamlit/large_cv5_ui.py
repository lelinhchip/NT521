"""Read-only results from the verified Large Public comparison."""
from pathlib import Path
import pandas as pd
import streamlit as st
from analysis_ui import compact_table, pct, label

DATA = Path(__file__).resolve().parents[1] / "experiments" / "large_cv5" / "20261224"
MODELS = ["TF-IDF + LR", "Frozen", "Fine-tune 5e-5", "Fine-tune 1e-5"]
SCORES = dict(zip(MODELS, ["score_tfidf","score_frozen","score_ft5","score_ft1"]))
METRICS = dict(accuracy="Accuracy",precision_0="Precision",recall_0="Recall",f1_0="F1 Overfitting",macro_f1="Macro-F1",auc="ROC-AUC")

@st.cache_data(show_spinner=False)
def get_tables():
    avg, folds, pooled, samples, history = [pd.read_csv(DATA / (n+".csv")) for n in
        ("mean_sd","metrics_by_fold","pooled_metrics","predictions_by_id","history")]
    if len(folds)!=20 or len(samples)!=9939 or not samples.id.is_unique or len(history)!=150:
        raise ValueError("Thiếu dữ liệu Large Public 5-fold")
    return avg, folds, pooled, samples, history

def large_cv5():
    avg,folds,pooled,samples,history=get_tables()
    st.markdown("#### Large Public · 5-fold trên 9.939 mẫu")
    st.caption("Bốn cấu hình dùng chung 5 bộ chia. Mỗi mẫu làm test một lần cho từng cấu hình. "
               "Lớp dương là Overfitting (0). Ngưỡng P(Correct) là 0,5.")
    st.markdown("**Trung bình ± độ lệch chuẩn của 5 fold (%)**")
    def cell(r,k):
        return f"{100*r[k+'_mean']:.2f} ± {100*r[k+'_sd']:.2f}".replace(".",",")
    compact_table(["Mô hình",*METRICS.values()],[[r.model,*[cell(r,k) for k in METRICS]]
                  for _,r in avg.iterrows()],MODELS[3])
    st.write("**Fine-tune 1e-5** đạt Accuracy cao nhất ở cả 5 fold. So với 5e-5, mô hình sửa đúng "
             "209 mẫu và sai thêm 44 mẫu, tức đúng thêm 165 mẫu trên toàn bộ tập test gộp.")
    st.caption("Dữ liệu Large Public có 9.939 dòng, gồm 9.629 cặp mã khác nhau trước khi chuẩn hóa. "
               "Chưa kiểm chứng trên dự án mới hay toàn bộ 49.694 mẫu của bài báo.")
    k=st.selectbox("So sánh theo fold",list(METRICS),format_func=METRICS.get,key="l5_metric")
    pivot=folds.pivot(index="fold",columns="model",values=k)[MODELS]
    st.line_chart(100*pivot,x_label="Fold",y_label=METRICS[k]+" (%)",height=245)
    compact_table(["Fold",*MODELS,"1e-5 trừ 5e-5 (điểm %)"],[
        [int(i),*[pct(r[m]) for m in MODELS],f"{100*(r[MODELS[3]]-r[MODELS[2]]):+.2f}".replace(".",",")]
        for i,r in pivot.iterrows()])
    with st.expander("Huấn luyện và chọn epoch trên validation"):
        metric=st.radio("Chỉ số qua 10 epoch",["val_macro_f1","val_bce","train_bce"],horizontal=True,key="l5_train")
        st.line_chart(history.pivot_table(index="epoch",columns="model",values=metric,aggfunc="mean"),
                      x_label="Epoch",y_label="Trung bình 5 fold",height=235)
        ep=folds[folds.model!=MODELS[0]].pivot(index="model",columns="fold",values="selected_epoch")
        compact_table(["Cấu hình",*[f"Fold {i}" for i in range(1,6)]],[[m,*[int(v) for v in ep.loc[m]]] for m in MODELS[1:]])
        st.caption("Chọn Macro-F1 validation cao nhất, ưu tiên BCE nhỏ hơn rồi epoch sớm hơn nếu hòa. TF-IDF không chọn epoch.")
    st.markdown("#### Số lỗi gộp trên 9.939 dự đoán ngoài mẫu của mỗi cấu hình")
    compact_table(["Cấu hình","TP","FN · bỏ sót","FP · báo nhầm","TN","Tổng lỗi"],
                  [[r.model,r.TP,r.FN,r.FP,r.TN,r.FN+r.FP] for r in pooled.itertuples()],MODELS[-1])
    st.write("34 mẫu cả bốn cùng sai gồm 19 bản vá Overfitting và 15 bản vá Correct.")
    st.caption("Nếu dự đoán Overfitting khi mã ngắn đi và Correct trong các trường hợp còn lại, "
               "quy tắc sai trên 1.598 mẫu. Fine-tune 1e-5 dự đoán đúng 1.546 trong số đó. "
               "Phân tích này chưa loại trừ ảnh hưởng của những đặc điểm dữ liệu khác.")
    a,b,c=st.columns(3)
    m=a.selectbox("Mô hình cần xem",MODELS,index=3,key="l5_model")
    f=b.selectbox("Fold kiểm thử",["Tất cả",1,2,3,4,5],key="l5_fold")
    mask={"Tất cả":samples.id.notna(),"Cả bốn cùng sai":samples.wrong_count.eq(4),
          "Bỏ sót":samples.label.eq(0)&samples[m].eq(1),"Báo nhầm":samples.label.eq(1)&samples[m].eq(0),
          "1e-5 sửa đúng so với 5e-5":samples.transition.eq("fixed"),
          "1e-5 sai thêm so với 5e-5":samples.transition.eq("regressed"),
          "Trái quy tắc độ dài":samples.against_length_rule.eq(1),
          "Hai vế giống hệt":samples.identical_input.eq(1)}
    kind=c.selectbox("Nhóm mẫu",list(mask),index=1,key="l5_kind")
    query=st.text_input("Tìm ID Large",placeholder="Ví dụ large-00041",key="l5_id").strip().lower()
    pick=samples[mask[kind]&samples.id.str.contains(query,regex=False)]
    if f!="Tất cả":pick=pick[pick.fold==f]
    st.write(f"**{len(pick):,} mẫu**".replace(",","."))
    if pick.empty:st.info("Không có mẫu khớp bộ lọc.")
    else:
        view=pick[["id","fold","label",m,SCORES[m],"wrong_count"]].copy()
        view.columns=["ID","Fold","Nhãn thật","Dự đoán","P(Correct)","Số mô hình sai"]
        for name in ["Nhãn thật","Dự đoán"]:view[name]=view[name].map(label)
        st.dataframe(view,hide_index=True,width="stretch",height=260)
        st.download_button("Tải các ID đã lọc",pick.to_csv(index=False).encode("utf-8-sig"),
                           "large_5fold_filtered.csv","text/csv",on_click="ignore")
    for col,(file,title) in zip(st.columns(3),[("slide_19","Bảng trình bày"),("metrics_by_fold","Kết quả từng fold"),("oof_predictions","39.756 dự đoán")]):
        col.download_button(title,(DATA/(file+".csv")).read_bytes(),file+".csv","text/csv",key="l5_"+file,on_click="ignore")
