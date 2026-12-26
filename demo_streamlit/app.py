"""NT521 · APPT. Run via Run_APPT.cmd from the repository."""
from pathlib import Path
from html import escape
import streamlit as st

st.set_page_config(page_title="APPT · Duyệt bản vá",page_icon=":material/difference:",layout="wide",initial_sidebar_state="collapsed")
from engine import CASES, MAX_CHARS, MODELS, Reviewer, benchmark, test_data, validate_pair
from analysis_ui import compact_table, dec, inspect_model, label, pct, research

from cv5_ui import comparison, cross_validation
from review_data import MODEL_NAMES, reviews
from paired_cv import BUDGETS, paired_report, review_scores
from encoder_cv import ALL_ENCODERS, ENCODER_NAMES, encoder_report, encoder_review_scores
from patch_preview import LARGE_CASES, LARGE_BRIEFS, LARGE_NOTES, compact_pair, highlighted_pair

st.html(Path(__file__).with_name("style.css"))
st.html("""<div class="brand"><div><h1><span class="appt">APPT</span>Trợ lý duyệt bản vá</h1>
<div class="sub">So sánh mã Java trước và sau khi sửa để chọn thay đổi cần kiểm tra kỹ.</div>
</div><div class="cpu">NT521 &nbsp; / &nbsp; CPU CỤC BỘ</div></div>""")

@st.cache_resource(show_spinner=False)
def get_engine():
    return Reviewer()

@st.cache_resource(show_spinner=False)
def get_data():
    return test_data()

@st.cache_resource(show_spinner=False)
def get_report():
    return benchmark(get_data())

S=st.session_state
A,B,C,D,E=CASES
CUSTOM = "Nhập mã Java"
LIVE = "Small · CPU trực tiếp"
SOURCES = {"Small": "Small · 1.183 mẫu", "Large": "Large · 9.939 mẫu", LIVE: LIVE, CUSTOM: CUSTOM}
ALL_FOUR = "So sánh 4 mô hình"
plans={"compare":"So sánh hai mô hình",**MODELS}
brief={
    **LARGE_BRIEFS,
    A:("line && 0 <= p && p < n","line && 0 <= p && p <= n"),
    B:("line && 0 <= p && p < n","(line && 0 <= p && p < n) || (p == n)"),
    C:("catch (ClassNotFoundException ex) {\n    throw new SerializationException(...);\n}",
       "catch (ClassNotFoundException ex) {\n    return object;\n}"),
    D:("if (orientation == HORIZONTAL) { … }\nelse if (orientation == VERTICAL) { … }",
       "if (3 == 0) {\n    /* cả hai nhánh vẽ */\n}"),
    E:("case REGULA_FALSI:\n    if (x == x1) { … }\n    break;","case REGULA_FALSI:\n    break;")
}
comments={
    **LARGE_NOTES,
    A:"A giữ điều kiện line và cho phép p bằng độ dài dòng. Hãy so sánh với B trên cùng đoạn gốc.",
    B:"B cho phép vế p == n tự làm điều kiện đúng, kể cả khi line sai. Thử đổi line trong phép thử bên dưới.",
    C:"Bản vá trả lại đối tượng ban đầu khi gặp lỗi. Hãy kiểm tra xem bên gọi có yêu cầu một bản sao độc lập không.",
    D:"Điều kiện 3 == 0 luôn sai nên cả hai nhánh vẽ đều không được chạy.",
    E:"Bản vá bỏ nhánh xử lý khi x == x1. Cần đối chiếu đặc tả của thuật toán tìm nghiệm trước khi kết luận."
}


def case_name(k):
    title = LARGE_CASES.get(k) or CASES.get(k)
    return f"{title}  ·  {k}" if title else k

def clear():
    S.pop("output",None)
    # Explicit values reset the browser toggle as well as the Python result.
    S["reveal"] = False
    S["show_truth"] = False

def go_to(k):
    clear()
    if S["source"] == CUSTOM:
        S["source"] = S.get("return_source", LIVE)
    S["case"] = k

def edit_pair(a,b):
    clear()
    S["source"] = CUSTOM
    S["before"]=a
    S["after"]=b


def show_code(before, after):
    highlight = before != after and st.toggle(
        "Tô màu thay đổi", value=True, key="highlight_code",
        help="Đỏ là phần bị bỏ, xanh là phần thêm vào. Tắt để sao chép mã gốc.")
    snippets = highlighted_pair(before, after) if highlight else (before, after)
    for col, name, src in zip(st.columns(2), ("Trước vá", "Sau vá"), snippets):
        col.markdown("**" + name + "**")
        if highlight:
            with col:
                st.html(f'<pre class="patch-code" tabindex="0" aria-label="{name}"><code>{src}</code></pre>')
        else:
            col.code(src, language="java", wrap_lines=True, height=190)


def result_card(name, detail, score, truth=None):
    good = int(score >= .5)
    status = ""
    if truth is not None:
        verdict = "Đúng" if good == truth else ("Sai · Bỏ sót" if truth == 0 else "Sai · Báo nhầm")
        status = f'<div class="explain">{verdict}</div>'
    st.html(f"""<div class="result">
    <div class="flex"><h4>{name} <span class="epoch"> · {detail}</span></h4>
    <span class="flag {'' if good else 'risk'}">{label(good)}</span></div>
    <div class="flex numbers"><span>P(Correct) &nbsp; <b class="value">{pct(score)}</b></span>
    <span>P(Overfitting) &nbsp; <b>{pct(1-score)}</b></span></div>
    <div class="meter"><div class="{'' if good else 'low'}" style="width:{100*score:.5f}%"></div></div>
    {status}</div>""")


def review_summary(scores, truth=None, comment=None):
    total = len(scores)
    flagged = sum(score < .5 for score in scores)
    if truth is not None:
        hits = flagged if truth == 0 else total - flagged
        title = f"Nhãn thật · {label(truth)}"
        message = f"{hits}/{total} mô hình dự đoán đúng."
        if comment:
            message += " " + comment
    else:
        title = "Nhận xét chung" if total > 1 else "Gợi ý kiểm tra"
        if flagged == total:
            message = "Ưu tiên kiểm tra điều kiện biên và hành vi bị bỏ qua."
        elif flagged:
            message = "Các mô hình chưa thống nhất. Hãy kiểm thử trường hợp thay đổi kết quả sau vá."
        else:
            message = "Tiếp tục duyệt mã và chạy kiểm thử hồi quy."
        if total > 1:
            count, prediction = (flagged, "Overfitting") if flagged else (total, "Correct")
            message = f"{count}/{total} mô hình dự đoán {prediction}. " + message
    st.html(f'<div class="review-note"><b>{title}</b> · {escape(message)}</div>')


def illustrate():
    if st.toggle("Thử điều kiện biên của A và B",key="compare_boundary"):
        st.write("Giả sử chỉ xử lý khi đang xem một dòng (line đúng) và 0 ≤ p ≤ n. Giữ p = n = 5 rồi thay đổi line.")
        line=st.toggle("Đang xử lý một dòng (line)",value=True,key="is_line")
        p=n=5
        before=line and 0<=p and p<n
        v=[line, before, line and 0<=p and p<=n, before or p==n]
        compact_table(["Mong đợi","Gốc","A","B"],[["Vào nhánh" if b else "Bỏ qua" for b in v]])
        if not line:
            st.warning("B vẫn vào nhánh vì p == n đúng dù line sai. A bỏ qua nhánh như mong đợi.")
        st.caption("Phép thử logic do người trình bày thiết kế. Mô hình chỉ dự đoán nhãn và điểm.")

review,inside,report=st.tabs(["Duyệt bản vá","Bên trong mô hình","Kết quả nghiên cứu"])
with review:
    source = st.radio("Nguồn bản vá", list(SOURCES), format_func=SOURCES.get, horizontal=True,
                      key="source", label_visibility="collapsed", on_change=clear)
    custom = source == CUSTOM
    featured = LARGE_CASES if source == "Large" else CASES
    if not custom:
        S["return_source"] = source
    archived = source in ("Small", "Large")
    results = {}
    try:
        data = reviews(source) if archived else ({} if custom else get_data())
    except Exception as exc:
        st.error(f"Không thể mở {source}. {exc}")
        st.stop()

    if custom:
        case = CUSTOM
        s2, s3 = st.columns([3.65, 1], vertical_alignment="bottom")
    else:
        if archived:
            s1, s2, run_col, s3 = st.columns([2.2, 1.55, 1.1, 1], vertical_alignment="bottom")
        else:
            s1, s2, s3 = st.columns([2.2, 1.45, 1], vertical_alignment="bottom")
        ids = [*featured, *sorted(data.keys() - featured.keys())]
        case = s1.selectbox("Chọn bản vá", ids, format_func=case_name, key="case", on_change=clear)
    if archived:
        choices = [ALL_FOUR, *MODEL_NAMES]
        if source == "Small":
            choices += [ALL_ENCODERS, *ENCODER_NAMES]
        plan = s2.selectbox("Chế độ dự đoán", choices, key="cv_plan", on_change=clear)
        encoder_mode = plan == ALL_ENCODERS or plan in ENCODER_NAMES
        version = run_col.selectbox("Kết quả 5-fold", ["50 epoch", "10 epoch"] if encoder_mode else list(BUDGETS),
                                    key="encoder_review_run" if encoder_mode else "review_run", on_change=clear)
        budget = BUDGETS[version]
        reveal = s3.toggle("Mở nhãn thật", key="show_truth")
        item = data[case]
        scores = {} if encoder_mode else item.scores.copy()
        details = {} if encoder_mode else {name: f"Fold {item.fold} · 24/12" for name in MODEL_NAMES}
        if budget:
            try:
                saved = encoder_review_scores(budget) if encoder_mode else review_scores(source, budget)
                for name, (score, epoch) in saved[case].items():
                    scores[name] = score
                    details[name] = f"Fold {item.fold} · Epoch {epoch}/{budget}"
            except Exception as exc:
                st.error(f"Không đọc được dự đoán ngày 26/12. {exc}")
                st.stop()
        run = (f"RQ2.3 · FT 5e-5 · checkpoint trong 1–{budget} epoch · dự đoán lưu sẵn"
               if encoder_mode else (f"26/12 · chọn theo validation trong 1–{budget} epoch · TF-IDF giữ từ 24/12"
                                     if budget else "24/12"))
        st.caption(f"{case} · Fold test {item.fold}/5 · {run} · Ngưỡng P(Correct) là 50%.")
    else:
        plan = s2.selectbox("Chế độ dự đoán", list(plans), format_func=plans.get, key="plan", on_change=clear)
        run = s3.button("Phân tích", type="primary", icon=":material/play_arrow:", width="stretch")
        st.caption("Chạy trực tiếp trên CPU · Checkpoint Small ngày 17/12 · Cần trọng số của mô hình đã chọn.")
    if custom:
        c1,c2=st.columns(2)
        before=c1.text_area("Trước vá",height=180,key="before",on_change=clear,
                            placeholder="Nhập đoạn Java ban đầu…")
        after=c2.text_area("Sau vá",height=180,key="after",on_change=clear,
                           placeholder="Nhập phiên bản đã sửa…")
        st.caption("Mã chỉ được xử lý như văn bản trên máy này. Dùng hai đoạn có cùng ngữ cảnh. Không có nhãn tham chiếu cho mã tự nhập.")
        if before.strip() and after.strip() and before != after and max(len(before), len(after)) <= MAX_CHARS:
            with st.expander("Xem thay đổi trong mã Java"):
                show_code(before, after)
    else:
        example = item.example if archived else data[case]
        before, after = example.buggy, example.fixed
        if case in brief:
            preview = brief[case]
            hint = "Đã rút gọn phần hiển thị."
            if case in (A, B):
                hint += " Biến line cho biết có đang xử lý dòng, p là vị trí và n là độ dài."
            elif case == "large-09727":
                hint += " Biến r là khoảng đang xét, k là giá trị cần tìm."
        else:
            preview = compact_pair(before, after, large=source == "Large")
            hint = ("Hai đoạn mã trong dữ liệu gốc giống hệt nhau." if before == after
                    else "Trích đoạn quanh thay đổi đầu tiên, đã thu gọn khoảng trắng.")
        old, new = highlighted_pair(*preview)
        st.html(f'<div class="codepair"><div><span>Trước vá</span><pre>{old}</pre></div>'
                f'<div><span class="now">Sau vá</span><pre>{new}</pre></div></div>')
        dataset = "Large" if source == "Large" else "Small"
        st.caption(f"{hint} Mô hình nhận hai đoạn gốc trong APPT {dataset}.")
        with st.expander("Đoạn mã thực sự đưa vào mô hình", expanded=False):
            show_code(before, after)
            st.button("Sửa bản sao",on_click=edit_pair,args=(before,after),icon=":material/edit:")
    if archived:
        models = ENCODER_NAMES if plan == ALL_ENCODERS else MODEL_NAMES if plan == ALL_FOUR else (plan,)
        truth = example.label if reveal else None
        for offset in range(0, len(models), 2):
            pair = models[offset:offset + 2]
            for col, model in zip(st.columns(len(pair)), pair):
                with col:
                    result_card(model, details[model], scores[model], truth)
        review_summary([scores[m] for m in models], truth, comments.get(case))
    else:
        identity=(case,plan,before,after)
        if run:
            clear()
            try:
                validate_pair(before,after)
                modes=list(MODELS) if plan=="compare" else [plan]
                results={}
                for mode in modes:
                    with st.spinner(f"Đang chạy {MODELS[mode]} trên CPU… Lần đầu cần nạp checkpoint."):
                        results[mode]=get_engine().predict(mode,before,after)
                S["output"]=(identity,results)
            except Exception as error:
                st.error(f"Chưa thể phân tích. {error}")
        current,results=S.get("output",(None,{}))
        if current!=identity:
            results={}
        if results:
            for col,item in zip(st.columns(len(results)),results.values()):
                with col:
                    result_card(MODELS[item["mode"]], f"Epoch {item['epoch']}", item["score"])
            review_summary([r["score"] for r in results.values()])
            st.caption("Suy luận trực tiếp trên CPU · Vạch giữa là ngưỡng 50%. Điểm dưới ngưỡng sẽ được gắn cờ Overfitting. Điểm cao không bảo đảm bản vá đúng.")
            if any(z["raw"]>512 for r in results.values() for z in r["tokens"]):
                st.warning("Đầu vào dài hơn 512 token. Mô hình giữ 256 token đầu và 256 token cuối của mỗi đoạn quá dài.")
            if not custom and st.toggle("Mở nhãn thật và đối chiếu với Kaggle",key="reveal"):
                y=data[case].label
                st.write(f"**Nhãn APPT Small · {label(y)}**  ·  {case}")
                try:
                    stats=get_report()
                    rows=[]
                    for mode,r in results.items():
                        saved=stats[mode]["scores"][case]
                        err=abs(saved-r["score"])
                        rows.append([MODELS[mode],dec(r["score"],6),dec(saved,6),
                                    "Khớp" if err<=1e-4 and r["prediction"]==int(saved>=.5) else "Kiểm tra lại",
                                    "Đúng" if r["prediction"]==y else ("Bỏ sót" if y==0 else "Báo nhầm")])
                    compact_table(["Mô hình","CPU","Kaggle","Sai số ≤ 0,0001","So với nhãn thật"],rows)
                except Exception as exc:
                    st.warning(f"Không thể đối chiếu kết quả lưu. {exc}")
                if case in comments:
                    st.write("**Gợi ý của người duyệt.** "+comments[case])
        else:
            st.caption("Bấm Phân tích để chạy checkpoint trên CPU. Nhãn thật được ẩn để bạn tự đánh giá trước.")
    if case in (A,B):
        illustrate()
    if case in featured:
        items = list(featured)
        pos = items.index(case)
        left, mid, right = st.columns(3)
        if pos > 0:
            left.button("Mẫu trước", on_click=go_to, args=(items[pos-1],), icon=":material/arrow_back:")
        mid.button("Nhập mã mới", on_click=edit_pair, args=("", ""), icon=":material/code:", width="stretch")
        if pos + 1 < len(items):
            nxt = items[pos+1]
            right.button("Tiếp theo · " + featured[nxt][0], on_click=go_to, args=(nxt,), width="stretch")
    elif custom:
        first = next(iter(LARGE_CASES)) if S.get("return_source") == "Large" else A
        st.button("Quay về mẫu A", on_click=go_to, args=(first,))
    else:
        st.button("Nhập mã mới",on_click=edit_pair,args=("",""))
with inside:
    if archived:
        st.info("Dự đoán 5-fold chỉ lưu điểm và nhãn. Để xem token, BERT và BiLSTM, "
                "hãy chọn **Small · CPU trực tiếp** hoặc **Nhập mã Java** rồi bấm **Phân tích**.")
        st.button("Dùng cặp mã này để chạy trên CPU", on_click=edit_pair, args=(before, after))
        st.caption("Mở tab Duyệt bản vá để chạy checkpoint Small ngày 17/12. Điểm có thể khác kết quả 5-fold.")
    else:
        inspect_model(results)


def reset_view(key):
    S[key] = None


with report:
    view = st.radio("Bộ kết quả", ["10 và 50 epoch", "RQ2.3 · 3 encoder", "Small · 5-fold", "Large · 5-fold", "Learning rate",
                                  "152 lỗi chung", "EDA và đối chiếu"],
                    horizontal=True, key="research_view", label_visibility="collapsed",
                    on_change=reset_view, args=("history_view",))
    with st.expander("Lịch sử thực nghiệm"):
        history = st.radio("Kết quả chia tập cố định", ["177 mẫu · 17/12", "Large · 23/12"],
                           index=None, horizontal=True, key="history_view",
                           on_change=reset_view, args=("research_view",))
    if view and view not in ("10 và 50 epoch", "RQ2.3 · 3 encoder"):
        st.caption("Lưu trữ · Các thí nghiệm đến ngày 24/12. Chọn 10 và 50 epoch để xem kết quả ngày 26/12.")
    if view == "EDA và đối chiếu":
        view = st.radio("Nội dung", ["EDA Small – Large", "Đối chiếu"], key="eda_view",
                        horizontal=True, label_visibility="collapsed")
    try:
        if view == "10 và 50 epoch":
            paired_report()
        elif view == "RQ2.3 · 3 encoder":
            encoder_report()
        elif view == "Small · 5-fold":
            cross_validation()
        elif view == "Large · 5-fold":
            from large_cv5_ui import large_cv5
            large_cv5()
        elif view == "Learning rate":
            from cv5_ui import learning_rate_view
            learning_rate_view()
        elif view == "152 lỗi chung":
            from error_ui import common_errors
            common_errors()
        elif view == "EDA Small – Large":
            from error_ui import dataset_comparison
            dataset_comparison()
        elif view == "Đối chiếu":
            from large_ui import compare_datasets
            comparison(get_report())
            compare_datasets()
        elif history == "Large · 23/12":
            from large_ui import large_view
            large_view()
        elif history == "177 mẫu · 17/12":
            research(get_report(), get_data())
    except Exception as exc:
        st.error(f"Không đọc được kết quả nghiên cứu. {exc}")
