"""Run from the repo with the demo environment. No checkpoint is needed."""
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main():
    app = AppTest.from_file(str(HERE / "app.py"), default_timeout=30).run()

    def check(*expected):
        assert not app.exception and not app.error, (app.exception, app.error)
        output = " ".join(h.proto.body for h in app.get("html"))
        for value in expected:
            assert value in output, value

    def switch(name):
        if name in ("177 mẫu · 17/12", "Large · 23/12"):
            app.radio(key="history_view").set_value(name).run()
        elif name in ("EDA Small – Large", "Đối chiếu"):
            app.radio(key="research_view").set_value("EDA và đối chiếu").run()
            app.radio(key="eda_view").set_value(name).run()
        else:
            app.radio(key="research_view").set_value(name).run()
        check()

    def size(n):
        check()
        assert len(app.dataframe[-1].value) == n, n

    check("74,25 ± 1,45", "65,68 ± 5,71", "73,46 ± 3,20", "+4,76")
    app.selectbox(key="paired_kind").set_value("Bỏ sót").run()
    size(147)
    app.radio(key="paired_budget").set_value(10).run()
    check("69,49 ± 5,19")
    size(204)
    app.radio(key="paired_data").set_value("large").run()
    check("99,02 ± 0,28")
    size(34)
    app.radio(key="paired_budget").set_value(50).run()
    check("99,08 ± 0,16", "97,71 ± 0,45")
    size(43)
    switch("Small · 5-fold")
    check("69,40 ± 2,36", "70,08 ± 2,02", "73,75 ± 2,14", "829")
    for model, n in [("fine-tune-bert1e-5", 150), ("fine-tune", 200), ("frozen", 154), ("tfidf", 177)]:
        app.selectbox(key="cv_model").set_value(model)
        app.selectbox(key="cv_kind").set_value("Bỏ sót").run()
        size(n)
    switch("Learning rate")
    check("+12,66", "-1,27", "0,267", "273")
    app.selectbox(key="lr_metric").set_value("f1").run()
    check("+15,05")
    for k in ("val_bce", "train_bce"):
        app.radio(key="lr_hist").set_value(k).run()
        check()
    switch("152 lỗi chung")
    for flag, n in [("1e-5 sửa đúng", 13), ("1e-5 vẫn sai", 139), ("Tất cả", 152)]:
        app.selectbox(key="err_flag").set_value(flag).run()
        size(n)
    size(152)
    check("58 / 648", "94 / 535", "0,6683")
    for name, n in [("Có cặp đảo chiều", 28), ("Vượt 512 token", 2),
                    ("Quy tắc độ dài sai", 118), ("Sát ngưỡng", 29), ("12 mẫu chuyên sâu", 12)]:
        app.selectbox(key="err_flag").set_value(name).run()
        size(n)
    for i in app.dataframe[-1].value.id:
        app.selectbox(key="err_case").set_value(i).run()
        check()
        assert any(i + " | " in block.value and "PASS" in block.value for block in app.code)
    app.selectbox(key="err_flag").set_value("Tất cả").run()
    app.selectbox(key="err_kind").set_value("FN · Bỏ sót").run()
    size(58)
    app.selectbox(key="err_fold").set_value("fold-4").run()
    size(26)
    app.text_input(key="err_id").set_value("00705").run()
    size(1)
    app.text_input(key="err_id").set_value("none").run()
    check()
    assert any("Không có mẫu khớp" in m.value for m in app.info)
    switch("EDA Small – Large")
    for stat in ["Mã sau ngắn hơn", "Hai vế giống nhau", "Vượt 512 token"]:
        app.selectbox(key="eda_stat").set_value(stat).run()
        check("9.939", "63,82%", "83,23%", "92,89%", "215/250", "248/428")
    check("94,00%", "93,60%", "98,74%")
    for key in ("fn", "fp", "f1", "recall"):
        app.selectbox(key="large_metric").set_value(key).run()
        check()
    switch("Large · 23/12")
    check("98,73%", "95,31%", "92,89%", "0,999123")
    size(3)
    app.radio(key="lg_part").set_value("val").run()
    check("98,93%", "96,31%")
    app.radio(key="lg_part").set_value("test").run()
    for mode, n in [("Ít nhất một mô hình sai", 164), ("Frozen · FN", 10),
                    ("Fine-tune · FP", 3), ("Tất cả", 1491)]:
        app.selectbox(key="lg_mode").set_value(mode).run()
        size(n)
    for key, n in [("against_rule", 250), ("trunc", 125), ("same", 141), ("changed", 1350)]:
        app.selectbox(key="lg_subset").set_value(key).run()
        size(n)
    app.selectbox(key="lg_subset").set_value("all").run()
    app.text_input(key="lg_query").set_value("09937").run()
    size(1)
    app.text_input(key="lg_query").set_value("missing").run()
    check()
    assert any("Không có mẫu khớp" in m.value for m in app.info)
    switch("177 mẫu · 17/12")
    check("61,02%", "58  ·  TP")
    switch("Đối chiếu")
    check("69,40%", "61,02%", "98,73%", "95,31%", "65,00%")
    check("79,72%", "70,08%", "73,75%")
    app.radio(key="paper_set").set_value("Large").run()
    check("99,13%", "98,29%")
    switch("Small · 5-fold")
    check("69,40 ± 2,36")
    print("PASS: 4-way CV5, LR, 13/139, 12 Java examples, EDA, Large, holdout and APPT")


if __name__ == "__main__":
    main()
