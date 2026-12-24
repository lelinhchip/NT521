"""Check both 5-fold datasets and transitions to the CPU demo without weights."""
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main():
    ui = AppTest.from_file(str(HERE / "app.py"), default_timeout=40).run()

    def cards(n):
        assert not ui.exception and not ui.error, (ui.exception, ui.error)
        items = [h.proto.body for h in ui.get("html") if 'class="result"' in h.proto.body]
        assert len(items) == n, items
        return " ".join(items)

    def button(name):
        next(b for b in ui.button if b.label == name).click().run()

    def source(name):
        ui.radio(key="source").set_value(name).run()

    assert len(ui.selectbox(key="case").options) == 1183
    assert ui.selectbox(key="case").value == "small-00453"
    cards(4)
    ui.selectbox(key="case").set_value("small-00750").run()
    data = cards(4)
    assert all(s in data for s in ("0,6461", "0,9755", "0,7586", "0,1844", "Fold 5"))
    assert "Nhãn thật" not in data
    ui.toggle(key="show_truth").set_value(True).run()
    assert cards(4).count("Sai · Bỏ sót") == 3
    for model in ("TF-IDF + LR", "Frozen", "Fine-tune 5e-5", "Fine-tune 1e-5"):
        ui.selectbox(key="cv_plan").set_value(model).run()
        assert model in cards(1)
    ui.selectbox(key="cv_plan").set_value("So sánh 4 mô hình").run()
    source("Large")
    assert len(ui.selectbox(key="case").options) == 9939
    assert "Nhãn thật" not in cards(4)
    assert ui.code[0].value == ui.code[1].value  # large-00001 is unchanged
    ui.selectbox(key="case").set_value("large-00041").run()
    assert all(s in cards(4) for s in ("0,0977", "0,0006", "0,4859", "0,0135", "Fold 1"))
    ui.toggle(key="show_truth").set_value(True).run()
    assert cards(4).count("Sai · Báo nhầm") == 4
    ui.selectbox(key="case").set_value("large-09939").run()
    assert "Nhãn thật" not in cards(4)
    code = [block.value for block in ui.code[:2]]
    button("Sửa bản sao")
    cards(0)
    assert [t.value for t in ui.text_area] == code
    assert len(ui.selectbox(key="plan").options) == 3
    button("Quay về mẫu A")
    cards(0)
    assert ui.selectbox(key="case").value == "small-00453"
    assert len(ui.selectbox(key="case").options) == 177
    button("Tiếp theo · B")
    assert ui.selectbox(key="case").value == "small-00809"
    button("Nhập mã mới")
    cards(0)
    assert all(not t.value for t in ui.text_area)
    source("Small")
    cards(4)
    print("PASS 11,122 patches, 4 models, label reveal, source changes, code copy and CPU controls")


if __name__ == "__main__":
    main()
