"""src/bench_nlvr2.py 와 src/per_image.py 의 single_prompt 경로 (docs/nlvr2_check.md). CPU, 모델 없음."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src import bench_nlvr2 as NV
from src import per_image as PI


def test_classify():
    assert NV.classify("Both images show a silver pail being used as a flower vase.")[0] == "forall"
    assert NV.classify("In both images, there are people working on a staircase.")[0] == "forall"
    assert NV.classify("Each image includes exactly one target mark.")[0] == "forall"
    assert NV.classify("At least one image shows a dog wearing a collar.")[0] == "exists"
    assert NV.classify("One image includes one pump-top jar, which is clear.")[0] == "exists"
    # 다른 절·사진 지칭이 붙으면 제외
    assert NV.classify("Each image shows a dog, and the right image shows a cat.") is None
    assert NV.classify("One image shows a silver horn and the other has a brass horn.") is None
    assert NV.classify("Both images show dogs on the left side.") is None
    assert NV.classify("The left image contains exactly two dogs.") is None


def test_per_image_statement():
    assert NV.per_image_statement("Both images", "show a silver pail") == ("The image shows a silver pail.", True)
    assert NV.per_image_statement("Both images", "are of a red car.") == ("The image is of a red car.", True)
    assert NV.per_image_statement("Each image", "contains exactly one cup.") == ("The image contains exactly one cup.", True)
    assert NV.per_image_statement("In both images,", "there are people.") == ("In the image, there are people.", True)
    assert NV.per_image_statement("At least one image", "shows a dog.") == ("The image shows a dog.", True)
    s, ok = NV.per_image_statement("Both images", "zoom in on a bird")
    assert s == "The image zoom in on a bird." and not ok


def test_ahash_and_hamming():
    a = np.zeros((32, 32, 3), np.uint8)
    a[:, 16:] = 255
    h = NV.ahash(Image.fromarray(a))
    assert len(h) == 16 and h == NV.ahash(Image.fromarray(a))
    assert h == "0f0f0f0f0f0f0f0f"                       # 왼쪽 어둡고 오른쪽 밝음 -> 행마다 00001111
    assert NV.hamming(h, h) == 0 and NV.hamming("0" * 16, "f" * 16) == 64


def _row(ident, sentence, label="True", split="dev"):
    c = NV.classify(sentence)
    return dict(identifier=ident, sentence=sentence, label=label, synset="dog", left_url=f"http://x/{ident}/0",
                right_url=f"http://x/{ident}/1", split=split, family=c[0], pre=c[1], rest=c[2])


def test_build_records():
    rows = [_row("dev-1-0-0", "Both images show a dog."), _row("dev-1-1-0", "Both images show a dog.", "False"),
            _row("test2-5-0-1", "One image shows a cat.", split="test2"), _row("dev-2-0-0", "Each image has a cup.")]
    ok = {"dev-1-0-img0.png": (True, "ok"), "dev-1-0-img1.png": (True, "ok"), "dev-1-1-img0.png": (True, "ok"),
          "dev-1-1-img1.png": (True, "ok"), "test2-5-0-img0.png": (True, "해시 없음"),
          "test2-5-0-img1.png": (True, "해시 없음"), "dev-2-0-img0.png": (True, "ok"),
          "dev-2-0-img1.png": (False, "해시 불일치")}
    recs, drop = NV.build_records(rows, ok, "imgs")
    assert [r["qid"] for r in recs] == ["dev-1-0-0", "dev-1-1-0", "test2-5-0-1"] and drop == {"해시 불일치": 1}
    r = recs[0]
    assert r["question"] == ("Is the following statement true for the 2 images? Statement: Both images show a dog. "
                             "Please answer with Yes or No.")
    assert r["single_prompt"] == ("Is the following statement true for the image? Statement: The image shows a dog. "
                                  "Please answer with Yes or No.")
    assert (r["qtype"], r["answer"], r["N"]) == ("forall_yes", "Yes", 2) and recs[1]["qtype"] == "forall_no"
    assert r["image_paths"] == ["imgs/dev-1-0-img0.png", "imgs/dev-1-0-img1.png"] and r["present_positions"] is None
    assert recs[0]["cluster"] == recs[1]["cluster"] and recs[0]["single_prompt_id"] == recs[1]["single_prompt_id"]
    assert recs[0]["hash_checked"] and not recs[2]["hash_checked"] and recs[2]["qtype"] == "exists_yes"


def test_per_image_single_prompt_path():
    nl = [dict(qid="a", cls="dog", N=2, image_ids=["i0", "i1"], image_paths=["p0", "p1"], present_positions=None,
               single_prompt="Q-dog", single_prompt_id="s1", qtype="forall_yes", answer="Yes", pair_id="a"),
          dict(qid="b", cls="dog", N=2, image_ids=["i0", "i1"], image_paths=["p0", "p1"], present_positions=None,
               single_prompt="Q-cat", single_prompt_id="s2", qtype="exists_no", answer="No", pair_id="b")]
    items, prompts = PI.collect_items(nl)
    assert set(items) == {"s1|i0", "s1|i1", "s2|i0", "s2|i1"} and prompts["s2|i1"] == "Q-cat"
    assert all(it["present"] == -1 for it in items.values())
    # 기존 문항: 키·질문·present 가 이전과 같다
    old = [dict(qid="c", cls="teddy bear", N=2, image_ids=[7, 8], image_paths=["a", "b"], present_positions=[1])]
    items, prompts = PI.collect_items(old)
    assert list(items) == ["teddy_bear|7", "teddy_bear|8"]
    assert [items[k]["present"] for k in items] == [0, 1]
    assert prompts["teddy_bear|7"] == PI.SINGLE_TEMPLATE.format(obj="teddy bear")


def test_per_image_aggregate_single_prompt(tmp_path):
    q = [dict(qid="a", pair_id="a", cls="dog", N=2, image_ids=["i0", "i1"], qtype="forall_yes", answer="Yes",
              single_prompt="Q", single_prompt_id="s1"),
         dict(qid="b", pair_id="b", cls="dog", N=2, image_ids=["i0", "i1"], qtype="exists_no", answer="No",
              single_prompt="R", single_prompt_id="s2")]
    qp = tmp_path / "q.jsonl"
    qp.write_text("".join(json.dumps(x) + "\n" for x in q))
    pd.DataFrame(dict(key=["s1|i0", "s1|i1", "s2|i0", "s2|i1"], m=[2.0, -1.0, -3.0, 0.5], model="t")).to_csv(
        tmp_path / "s.csv", index=False)

    class A:
        single, questions, out = str(tmp_path / "s.csv"), str(qp), str(tmp_path / "agg.csv")
    PI.aggregate(A)
    g = pd.read_csv(tmp_path / "agg.csv").set_index("qid")
    assert g.loc["a", "m"] == -1.0 and g.loc["a", "rule"] == "min" and g.loc["b", "m"] == 0.5 and g.loc["b", "rule"] == "max"


def test_cluster_resamples():
    cl = np.array(["x", "x", "y", "y", "y", "z"])
    for idx in NV.cluster_resamples(cl, 20, np.random.default_rng(0)):
        picked = pd.Series(cl[idx]).value_counts()
        assert all(picked[c] % {"x": 2, "y": 3, "z": 1}[c] == 0 for c in picked.index)


def test_report_end_to_end(tmp_path):
    rows = []
    for k in range(6):
        for p, lab in enumerate(["True", "True", "False", "False"]):
            sent = f"Both images show a dog number {k}." if k < 3 else f"One image shows a cat number {k}."
            rows.append(_row(f"dev-{k}-{p}-0", sent, lab))
    ok = {f"dev-{k}-{p}-img{j}.png": (True, "ok") for k in range(6) for p in range(4) for j in range(2)}
    recs, _ = NV.build_records(rows, ok, "imgs")
    qp = tmp_path / "q.jsonl"
    qp.write_text("".join(json.dumps(r) + "\n" for r in recs))
    raw = tmp_path / "raw"
    raw.mkdir()
    qids = [r["qid"] for r in recs]
    yes = np.array([r["answer"] == "Yes" for r in recs])
    pd.DataFrame(dict(qid=qids, m=np.where(yes, 0.5, 0.3))).to_csv(raw / "nlvr2_e1_t.csv", index=False)
    m1 = np.where(yes, 2.0, -2.0)
    pd.DataFrame(dict(qid=qids, m=m1, m_mean=m1 / 2, m_min=m1, m_max=m1)).to_csv(raw / "nlvr2_m1_agg_t.csv", index=False)
    pd.DataFrame(dict(qid=qids, m=np.where(yes, 1.0, -1.0))).to_csv(raw / "nlvr2_s1_B_t_both_m1min.csv", index=False)
    M = NV.find_methods(str(raw), "t")
    assert list(M) == ["바닐라", "m1-평균", "m1-규칙", "M1-Min 학생"]
    txt = NV.report("t", str(raw), str(qp), str(tmp_path / "ana"), nb=20)
    assert "forall" in txt and "exists" in txt
    Mt = pd.read_csv(tmp_path / "ana" / "metrics_t.csv")
    v = Mt[(Mt.subset == "forall") & (Mt.method == "바닐라")].set_index("metric").value
    assert v["fy"] == 1.0 and v["auc"] == 1.0
    s = Mt[(Mt.subset == "exists") & (Mt.method == "M1-Min 학생")].set_index("metric").value
    assert s["acc"] == 1.0
    E = pd.read_csv(tmp_path / "ana" / "errors_t.csv")
    assert E[(E.subset == "forall") & (E.cat == "B")].n.iloc[0] == 6        # 정답 No 6문항: 바닐라 Yes, m1 No


REAL = Path(NV.OUT_DIR) / NV.QFILE


@pytest.mark.skipif(not REAL.exists(), reason="data/nlvr2/quant.jsonl 이 없음 (bash logs/fetch_nlvr2.sh)")
def test_real_questions():
    D = pd.DataFrame([json.loads(l) for l in open(REAL)])
    assert D.qid.is_unique and set(D.family) == {"forall", "exists"} and (D.N == 2).all()
    assert all(NV.classify(s)[0] == f for s, f in zip(D.sentence, D.family))
    if all(Path(p).exists() for p in D.image_paths.iloc[0]):
        assert NV.check() == []
