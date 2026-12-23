"""Streamlit views over model outputs and independently recomputed metrics."""
import html
import pandas as pd
import streamlit as st
from engine import ALL, MODELS

def dec(n, d=4):
    return f"{n:.{d}f}".replace(".", ",")

def pct(n):
    return dec(100*n,2)+"%"

def label(y):
    return ("Overfitting","Correct")[int(y)]

def shape(dim):
    return " × ".join(str(k) for k in dim)

def compact_table(headers, rows, highlight=None):
    def row(v, head=False):
        cls = ' class="emph"' if str(v[0]) == highlight else ""
        tag = "th" if head else "td"
        return "<tr"+cls+">"+"".join(f"<{tag}>{html.escape(str(x))}</{tag}>" for x in v)+"</tr>"
    st.html('<div class="tbl"><table><thead>'+row(headers,True)+'</thead><tbody>'+
            "".join(row(r) for r in rows)+'</tbody></table></div>')

def inspect_model(results):
    if not results:
        st.info("Hãy chạy phân tích trong mục Duyệt bản vá để xem các giá trị đo trực tiếp.")
        return
    opts = list(results)
    key = st.radio("Xem lần chạy",opts,format_func=MODELS.get,horizontal=True,key="inspector")
    r = results[key]
    t = r["trace"]
    x, y = r["tokens"]
    number = lambda n: f"{n:,}".replace(",",".")
    train = "Giữ nguyên trọng số BERT khi huấn luyện." if key=="frozen" else "Cập nhật cả BERT khi huấn luyện."
    st.write(f"**{MODELS[key]} · Epoch {r['epoch']}**  ·  {train} Có {number(r['trainable'])} / {number(r['total'])} tham số cho phép học. Khi dự đoán, trọng số giữ nguyên.")
    l, right = st.columns([1.1,1],gap="large")
    with l:
        st.markdown("#### Đường đi của dữ liệu")
        compact_table(["Thành phần","Kích thước"],[
            ["BERT · trước vá",shape(t["bert"][0])],
            ["BERT · sau vá",shape(t["bert"][1])],
            ["Ghép cat, bỏ đệm chung",shape(t["packed"])],
            ["BiLSTM · trạng thái h_n",shape(t["hidden"])],
            ["Ghép hai chiều cuối",shape(t["head"])],
            ["Lớp tuyến tính",shape(t["out"])]])
        st.caption("Một cặp mã dùng chung BERT. Mỗi vị trí ghép 768 + 768 đặc trưng. BiLSTM có 2 lớp × 2 chiều, mỗi chiều 256 đặc trưng.")
    with right:
        st.markdown("#### Từ logit đến quyết định")
        st.code(f"z = {r['logit']:.6f}\nsigmoid(z) = 1 / (1 + exp(-z))\nP(Correct) = {r['score']:.6f}",language="text")
        sign = "≥" if r["prediction"] else "<"
        st.write(f"**{dec(r['score'])} {sign} 0,5**  ·  {label(r['prediction'])}")
        st.caption("So sánh ngưỡng bằng điểm chưa làm tròn. Điểm chưa được hiệu chuẩn trên dự án mới.")
        st.write(f"**Thời gian chạy mạng**  {r['forward_ms']} ms trên CPU")
        st.caption("Chỉ tính lần truyền xuôi, không tính đọc trọng số và tách token.")
    st.markdown("#### Token, ID và attention mask")
    side = st.radio("Chọn đầu vào", ["Trước vá", "Sau vá"], horizontal=True, key="tok_side")
    v = x if side=="Trước vá" else y
    st.write(f"Ban đầu **{v['raw']}** token kể cả [CLS], [SEP]. Giữ **{v['kept']}**, đệm **{512-v['kept']}**. Mask 1 cho token thật, 0 cho phần đệm.")
    if v["raw"]>512:
        st.warning("Đã cắt chuỗi. Mô hình chỉ giữ 256 token đầu và 256 token cuối.")
    frame=pd.DataFrame({"Vị trí":range(512),"Token":v["tokens"],"Token ID":v["ids"],"Attention mask":v["mask"]})
    if not st.checkbox("Hiện cả vị trí đệm [PAD]",key="all_tokens"):
        frame=frame.iloc[:v["kept"]]
    st.dataframe(frame,hide_index=True,width="stretch",height=230)
    with st.expander("Xem 8 giá trị đầu của từng vector"):
        compact_table(["Biểu diễn"] + [str(i) for i in range(8)],
          [[name]+[dec(e,3) for e in vec] for name,vec in zip(
              ("[CLS] trước","[CLS] sau","Đầu vào Linear"), [*t["embedding"],t["features"]])])
        st.caption("Các giá trị lấy từ lần chạy vừa rồi. Một chiều đơn lẻ không chỉ ra nguyên nhân dự đoán.")

def research(stats, data):
    import altair as alt
    st.markdown("#### APPT Small · 177 bản vá kiểm thử")
    st.caption("Điểm đã lưu từ Kaggle ngày 17/12/2026. Chia theo nhóm với seed 42, train 829, validation 177, test 177. Các phép tính bên dưới dùng Overfitting (0) làm lớp dương.")
    rows=[]
    for m, name in ALL.items():
        v=stats[m]["metrics"]
        rows.append([name,str(round(v["accuracy"]*v["n"]))+"/177"]+[pct(v[k]) for k in ("accuracy","precision","recall","f1")]+[dec(v["roc_auc"])])
    compact_table(["Mô hình","Đúng","Accuracy","Precision","Recall","F1","ROC-AUC"],rows,"Fine-tune")
    st.caption("Fine-tune đúng nhiều hơn TF-IDF 3 mẫu. Frozen có ROC-AUC cao nhất. Đây là bộ chia dùng cho demo trực tiếp. Chọn Đối chiếu để xem thêm kết quả 5-fold.")
    left,right=st.columns([1,1],gap="large")
    with left:
        st.markdown("#### Ma trận nhầm lẫn")
        m=st.radio("Mô hình",list(ALL),format_func=ALL.get,horizontal=True,key="cm_mode",label_visibility="collapsed")
        (tp,fn),(fp,tn)=stats[m]["metrics"]["confusion_matrix"]
        compact_table(["Nhãn thật","Gắn cờ","Không gắn cờ"],[
            ["Overfitting",f"{tp}  ·  TP",f"{fn}  ·  FN"],
            ["Correct",f"{fp}  ·  FP",f"{tn}  ·  TN"],
            ["Tổng",tp+fp,fn+tn]])
        st.write(f"**{tp}/{tp+fp}** cảnh báo đúng. Mô hình bỏ sót **{fn}/{tp+fn}** bản Overfitting và báo nhầm **{fp}/{fp+tn}** bản Correct.")
        st.caption(f"Precision = {tp}/{tp+fp}  ·  Recall = {tp}/{tp+fn}  ·  Ngưỡng P(Correct) = 0,5.")
    with right:
        st.markdown("#### Đường ROC")
        points=[{"X":x,"Y":y,"Mô hình":ALL[k],"i":i} for k in stats for i,(x,y) in enumerate(stats[k]["curve"])]
        scales=alt.Scale(domain=[0,1],nice=False)
        chart=alt.Chart(pd.DataFrame(points)).mark_line(strokeWidth=2.4).encode(
            x=alt.X("X:Q",title="Tỉ lệ báo nhầm",scale=scales),y=alt.Y("Y:Q",title="Tỉ lệ phát hiện",scale=scales),
            color=alt.Color("Mô hình:N",scale=alt.Scale(domain=list(ALL.values()),range=["#00796b","#375bc2","#bf6417"]),legend=alt.Legend(title=None,orient="bottom")),
            order="i:Q",tooltip=["Mô hình:N",alt.Tooltip("X:Q",format=".3f"),alt.Tooltip("Y:Q",format=".3f")])
        diag=alt.Chart(pd.DataFrame({"X":[0,1],"Y":[0,1]})).mark_line(strokeDash=[4,5],color="#9caab9").encode(x="X:Q",y="Y:Q")
        st.altair_chart((chart+diag).properties(height=225),use_container_width=True,theme=None)
    with st.expander("Tra cứu dự đoán theo ID và loại lỗi"):
        kind=st.radio("Lọc mẫu",["Tất cả","Bỏ sót","Báo nhầm","Dự đoán đúng"],horizontal=True)
        lookup=[]
        for k,d in data.items():
            p=stats[m]["scores"][k]
            pred=int(p>=.5)
            state="Dự đoán đúng" if pred==d.label else ("Bỏ sót" if pred else "Báo nhầm")
            if kind=="Tất cả" or kind==state:
                lookup.append({"ID":k,"Nhãn thật":label(d.label),"Dự đoán":label(pred),"P(Correct)":round(p,6),"Kết quả":state})
        st.write(f"**{ALL[m]}** · {len(lookup)} mẫu. Chọn ID trong mục Duyệt bản vá để chạy trực tiếp.")
        st.dataframe(pd.DataFrame(lookup),width="stretch",hide_index=True,height=260)
