"""Run the demo through both CPU checkpoints, independent of Streamlit."""
import math
from engine import CASES, MODELS, Reviewer, benchmark, test_data, validate_pair

def main():
    data = test_data()
    saved = benchmark(data)
    assert saved["fine-tune"]["metrics"]["confusion_matrix"] == [[58,39],[30,50]]
    assert saved["frozen"]["metrics"]["confusion_matrix"] == [[54,43],[37,43]]
    assert data["small-00453"].buggy == data["small-00809"].buggy
    for bad in [("", "foo"), ("bar", "  "), ("x", "x")]:
        try:
            validate_pair(*bad)
        except ValueError:
            continue
        raise AssertionError("Expected invalid inputs to be rejected")
    app = Reviewer()
    for mode in MODELS:
        for k in CASES:
            x = data[k]
            result = app.predict(mode,x.buggy,x.fixed)
            p = result["score"]
            expected = saved[mode]["scores"][k]
            t = result["trace"]
            diff = abs(p-expected)
            print(mode,k,round(p,7),"expected",round(expected,7),"delta",f"{diff:.2g}",
                  "ms",result["forward_ms"],"packed",t["packed"],"epoch",result["epoch"],flush=True)
            assert diff <= 1e-4 and result["prediction"] == int(expected>=.5)
            assert abs(1/(1+math.exp(-result["logit"]))-p)<1e-6
            assert t["bert"] == [[1,512,768]]*2 and t["hidden"] == [4,1,256]
            assert t["packed"] == [max(v["kept"] for v in result["tokens"]),1536]
            assert t["head"] == [1,512] and t["out"] == [1,1]
        r = app.predict(mode,"return a;","return a + 1;")
        print(mode,"custom",r["score"],r["trainable"],r["total"],flush=True)
        r = app.predict(mode,"return a;","int value = 1; "*180)
        assert r["tokens"][1]["raw"]>512 and r["tokens"][1]["kept"]==512
    print("PASS: 10 predictions, 2 custom pairs, 2 truncations, hooks, AUC, input guards.")
if __name__ == "__main__":
    main()
