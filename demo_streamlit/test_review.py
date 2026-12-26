"""Check both 5-fold datasets and transitions to the CPU demo without weights."""
import sys
import re
from html import unescape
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
        notes = [h.proto.body for h in ui.get("html") if 'class="review-note"' in h.proto.body]
        assert len(notes) == int(n > 0)
        assert all("P(Overfitting)" in h and "1 − P(Correct)" not in h for h in items)
        for card in items:
            values = re.findall(r"([0-9]+,[0-9]{2})%", card)
            assert len(values) == 2 and sum(int(v.replace(",", "")) for v in values) == 10000
        return " ".join(items)

    def markup(prefix):
        return [h.proto.body for h in ui.get("html") if h.proto.body.startswith(prefix)]

    def button(name):
        next(b for b in ui.button if b.label == name).click().run()

    def source(name):
        ui.radio(key="source").set_value(name).run()

    assert len(ui.selectbox(key="case").options) == 1183
    assert ui.selectbox(key="case").value == "small-00453"
    assert "Epoch 36/50" in cards(4) and "0,02%" in cards(4)
    ui.toggle(key="show_truth").set_value(True).run()
    ui.selectbox(key="review_run").set_value("10 epoch").run()
    assert "Epoch 4/10" in cards(4) and "3,62%" in cards(4)
    assert not ui.toggle(key="show_truth").value
    ui.selectbox(key="review_run").set_value("Bản 24/12").run()
    assert "36,57%" in cards(4)
    brief = markup('<div class="codepair">')[0]
    assert '<mark class="removed">&lt;</mark>' in brief
    assert '<mark class="added">&lt;=</mark>' in brief
    assert "4/4 mô hình dự đoán Overfitting" in markup('<div class="review-note">')[0]
    ui.selectbox(key="case").set_value("small-00750").run()
    assert "true" in markup('<div class="codepair">')[0]
    data = cards(4)
    assert all(s in data for s in ("64,61%", "97,55%", "75,86%", "18,44%", "Fold 5"))
    assert "Nhãn thật" not in data
    assert "1/4 mô hình dự đoán Overfitting" in markup('<div class="review-note">')[0]
    ui.toggle(key="show_truth").set_value(True).run()
    assert cards(4).count("Sai · Bỏ sót") == 3
    for model in ("TF-IDF + LR", "Frozen", "Fine-tune 5e-5", "Fine-tune 1e-5"):
        ui.selectbox(key="cv_plan").set_value(model).run()
        assert model in cards(1)
    ui.selectbox(key="cv_plan").set_value("So sánh 4 mô hình").run()
    source("Large")
    ui.selectbox(key="review_run").set_value("50 epoch").run()
    assert "Epoch 11/50" in cards(4)
    ui.selectbox(key="review_run").set_value("Bản 24/12").run()
    assert len(ui.selectbox(key="case").options) == 9939
    assert "Nhãn thật" not in cards(4)
    assert ui.selectbox(key="case").value == "large-09727"
    assert len(set(ui.selectbox(key="case").options)) == 9939
    preview = markup('<div class="codepair">')[0]
    assert '<mark class="removed">r.contains(k)</mark>' in preview
    assert '<mark class="added">true</mark>' in preview
    assert "2/4 mô hình dự đoán Overfitting" in markup('<div class="review-note">')[0]
    ui.toggle(key="show_truth").set_value(True).run()
    assert cards(4).count("Sai · Bỏ sót") == 2
    assert "k nằm ngoài" in markup('<div class="review-note">')[0]
    for letter, sample in zip("BCDE", ("04558", "01203", "02075", "05918")):
        button("Tiếp theo · " + letter)
        assert ui.selectbox(key="case").value == "large-" + sample
        assert not ui.toggle(key="show_truth").value
        assert "<mark" in markup('<div class="codepair">')[0]
        cards(4)
    button("Mẫu trước")
    assert ui.selectbox(key="case").value == "large-02075"
    ui.selectbox(key="case").set_value("large-00001").run()
    assert ui.code[0].value == ui.code[1].value
    assert "<mark" not in markup('<div class="codepair">')[0]
    assert any("giống hệt nhau" in text.value for text in ui.caption)
    ui.selectbox(key="case").set_value("large-00041").run()
    assert all(s in cards(4) for s in ("9,77%", "0,06%", "48,59%", "1,35%", "Fold 1"))
    old, new = markup('<pre class="patch-code"')
    summary = markup('<div class="codepair">')[0]
    assert '<mark class="removed">==</mark>' in summary and '<mark class="added">!=</mark>' in summary
    assert '<mark class="removed">==</mark>' in old and '<mark class="added">!=</mark>' in new
    ui.toggle(key="highlight_code").set_value(False).run()
    assert [unescape(re.sub("<[^>]+>", "", h)) for h in (old, new)] == [c.value for c in ui.code[:2]]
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
    cards(4)
    assert ui.selectbox(key="case").value == "large-09727"
    source("Small · CPU trực tiếp")
    cards(0)
    assert ui.selectbox(key="case").value == "small-00453"
    assert len(ui.selectbox(key="case").options) == 177
    button("Tiếp theo · B")
    assert ui.selectbox(key="case").value == "small-00809"
    button("Nhập mã mới")
    cards(0)
    assert all(not t.value for t in ui.text_area)
    ui.text_area(key="before").set_value('return "<i>hello</i>";').run()
    ui.text_area(key="after").set_value('return "<i>world</i>";').run()
    old, new = markup('<pre class="patch-code"')
    assert "&lt;i&gt;" in old and "<i>" not in new
    assert '<mark class="added">world</mark>' in new
    source("Small")
    cards(4)
    print("PASS 11,122 patches, 4 models, label reveal, source changes, code copy and CPU controls")


if __name__ == "__main__":
    main()
