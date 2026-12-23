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
        app.radio(key="research_view").set_value(name).run()
        check()

    def size(n):
        check()
        assert len(app.dataframe[-1].value) == n, n

    check("69,40 ± 2,36")
    switch("152 lỗi chung")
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
    switch("177 mẫu · 17/12")
    check("61,02%", "58  ·  TP")
    switch("Đối chiếu")
    check("69,40%", "61,02%")
    switch("5-fold · 23/12")
    check("69,40 ± 2,36")
    print("PASS: 152 shared errors, 12 Java examples, EDA, holdout and CV5")


if __name__ == "__main__":
    main()
