"""Run with the demo environment, from the repository root."""
import sys
from pathlib import Path
from streamlit.testing.v1 import AppTest

def main():
    here=Path(__file__).resolve().parent
    sys.path.insert(0,str(here))
    ui=AppTest.from_file(str(here/'app.py'),default_timeout=40).run()
    def check(n=None):
        assert not ui.exception and not ui.error,(ui.exception,ui.error)
        if n is not None:assert len(ui.dataframe[-1].value)==n
        return ' '.join(i.proto.body for i in ui.get("html"))
    ui.radio(key="research_view").set_value("Large · 5-fold").run()
    content=check(34)
    for value in ["98,90 ± 0,07","98,87 ± 0,08","99,88 ± 0,07","4.760".replace(".",""),"1e-5"]:
        assert value in content,value
    for val,n in [("Bỏ sót",61),("Báo nhầm",48),("1e-5 sửa đúng so với 5e-5",209),
                  ("1e-5 sai thêm so với 5e-5",44),("Trái quy tắc độ dài",1598),("Hai vế giống hệt",1027),("Tất cả",9939)]:
        ui.selectbox(key="l5_kind").set_value(val).run()
        check(n)
    for k in ["precision_0","recall_0","f1_0","macro_f1","auc","accuracy"]:
        ui.selectbox(key="l5_metric").set_value(k).run()
        check(9939)
    ui.radio(key='l5_train').set_value('val_bce').run()
    ui.selectbox(key='l5_fold').set_value(5).run()
    check(1987)
    ui.selectbox(key='l5_fold').set_value('Tất cả')
    ui.selectbox(key='l5_kind').set_value('Bỏ sót')
    for m,n in zip(['TF-IDF + LR','Frozen','Fine-tune 5e-5','Fine-tune 1e-5'],[125,100,166,61]):
        ui.selectbox(key='l5_model').set_value(m).run()
        check(n)
    ui.selectbox(key='l5_kind').set_value('Tất cả')
    ui.text_input(key='l5_id').set_value('large-00041').run()
    check(1)
    ui.text_input(key='l5_id').set_value('no-sample').run()
    check()
    assert any('Không có mẫu' in i.value for i in ui.info)
    ui.radio(key="research_view").set_value("EDA và đối chiếu").run()
    ui.radio(key="eda_view").set_value("Đối chiếu").run()
    ui.radio(key="paper_set").set_value("Large").run()
    content=check()
    assert all(x in content for x in ('98,90%','99,13%','98,73%','97,24%','NT521 CV5'))
    print("PASS Large Public 5-fold, filters, metrics, histories and comparison")
if __name__=='__main__':main()
