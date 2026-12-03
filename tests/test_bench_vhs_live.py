"""src/bench_vhs.py, src/bench_live.py, src/bench_common.py (docs/external_benchmarks.md). CPU, 모델 없음."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import bench_common as BC
from src import bench_live as LV
from src import bench_vhs as VH


# ------------------------------------------------------------------ Visual Haystacks
def _vq(kind, ans, pos, neg, anc="a teddy bear", tgt="a cell phone"):
    w = "all" if kind == "ALL" else "any"
    return {"conversations": [{"from": "user", "value": f"For all images with {anc}, do {w} of them contain {tgt}?"},
                              {"from": "gpt", "value": ans}],
            "needle": anc, "target": tgt, "pos_image": pos, "neg_image": neg}


def p(i, sp="train2017"):
    return f"{sp}/{i:012d}.jpg"


def test_vhs_parse_and_build():
    assert VH.parse_item(_vq("ALL", "no", [p(1)], [p(2)]))[1:] == ("No", "forall", "teddy bear", "cell phone")
    assert VH.parse_item(_vq("ANY", "yes", [p(1)], [p(2)], tgt="an apple"))[1:] == ("Yes", "exists", "teddy bear", "apple")
    data = {3: [_vq("ALL", "yes", [p(1), p(2)], [p(3, "val2017")]), _vq("ANY", "no", [p(4), p(5)], [p(9)]),
                _vq("ALL", "no", [p(6), p(7)], [p(8)])]}
    pres = {1: {"teddy bear", "cell phone"}, 2: {"teddy bear", "cell phone"}, 3: {"cell phone"},
            6: {"teddy bear"}, 7: {"teddy bear"}, 8: {"cell phone"}}
    recs, counts = VH.build_records(data, excl1={9}, excl123={9, 6}, pres=pres)
    assert counts == {3: {"total": 3, "kept": 2}} and [r["qid"] for r in recs] == ["vhs-n03-0000", "vhs-n03-0002"]
    r = recs[0]
    assert r["question"].endswith("cell phone? Please answer with Yes or No.") and r["qtype"] == "forall_yes"
    assert sorted(r["image_ids"]) == [1, 2, 3] and r["image_paths"][r["image_ids"].index(3)] == "val2017/000000000003.jpg"
    assert sorted(r["image_ids"][k] for k in r["needle_positions"]) == [1, 2]
    assert sorted(r["image_ids"][k] for k in r["present_positions"]) == [1, 2, 3]
    assert r["clean_s123"] and not recs[1]["clean_s123"] and r["cluster"] == "teddy bear|cell phone"
    again, _ = VH.build_records(data, {9}, {9}, pres)
    assert again[0]["image_ids"] == r["image_ids"]                      # 순서는 문항 id 로 고정
    aux = VH.aux_records(recs)
    assert [a["qid"] for a in aux[:2]] == ["vhs-n03-0000|a", "vhs-n03-0000|t"] and aux[1]["cls"] == "cell phone"
    with pytest.raises(ValueError):
        VH.build_records({2: [_vq("ALL", "yes", [p(1)], [p(2), p(3)])]}, set(), set(), {})


def test_vhs_m1_scores():
    Q = pd.DataFrame([dict(qid="x", anchor="dog", target="cat", family="forall", image_ids=[1, 2, 3]),
                      dict(qid="y", anchor="dog", target="cat", family="exists", image_ids=[1, 2, 3])]).set_index("qid")
    # 사진 1: 개 있음·고양이 있음, 사진 2: 개 있음·고양이 없음, 사진 3: 개 없음·고양이 있음
    single = pd.DataFrame(dict(key=["dog|1", "dog|2", "dog|3", "cat|1", "cat|2", "cat|3"], m=[5, 4, -6, 3, -2, 7]))
    s = VH.m1_scores(single, Q)
    assert s["x"] == -2.0          # min(max(-5,3), max(-4,-2), max(6,7)) = min(3, -2, 7)
    assert s["y"] == 3.0           # max(min(5,3), min(4,-2), min(-6,7)) = max(3, -2, -6)


# ------------------------------------------------------------------ LIVE
def test_live_text_rules():
    assert LV.family("Is there a lid in image 1?") == "single"
    assert LV.family("Is the motorcycle black in any of image 1 and image 4?") == "exists"
    assert LV.family("Is there a zebra in each of image 1 and image 3?") == "forall"
    assert LV.targets("14") == [0, 3] and LV.mentioned("in any of image 1, image 2 and image 4") == [0, 1, 3]
    assert LV.single_question("Is there a lid in image 1?") == ("Is there a lid in the image?", True)
    assert LV.single_question("Is any person smiling in any of image 1, image 2, image 3 and image 4?") == \
        ("Is any person smiling in the image?", True)
    assert LV.single_question("Is the tray made of plastic in each of image 2 and image 3?")[0] == \
        "Is the tray made of plastic in the image?"
    assert not LV.single_question("Is image 2 brighter than image 3?")[1]


def _li(qtype, yq, nq, ids=(1, 2, 3, 4)):
    return dict(type="UIC", qtype=qtype, image_id=[f"COCO_val2014_{i:012d}.jpg" for i in ids], yes_question=yq, no_question=nq)


def test_live_items_match_build():
    rows = {"objects": [
        _li("13", "Is there a zebra in each of image 1 and image 3?", "Is there a bear in each of image 1 and image 3?"),
        _li("24", "Is there a dog in any of image 2 and image 4?", "Is there a cat in any of image 2 and image 4?"),
        _li("123", "Is there a cup in any of image 1, image 2 and image 3?", "Is there a fork in any of image 1, image 2 and image 3?"),
        _li("2", "Is there a lid in image 2?", "Is there a hat in image 2?"),
        _li("4", "Is there a hat in image 4?", "Is there a no-hat in image 4?"),                      # 부정어
        _li("14", "Is there a lion in each of image 1 and image 3?", "Is there a cow in each of image 1 and image 3?"),  # 번호 불일치
        _li("12", "Is there a car in each of image 1 and image 2?", "Is there a bus in each of image 1 and image 2?", (5, 6, 7, 8)),  # 겹침
    ]}
    items, drop = LV.items(rows, excl={7})
    assert drop == {"학습·val 사진 겹침": 1, "부정어": 1, "형식": 1}
    assert [r["family"] for r in items] == ["forall", "exists", "exists", "single"]
    sel = LV.match(items)
    assert [(r["family"], r["match"]) for r in sel] == [("forall", "∀"), ("exists", "같은 지정 사진 수"), ("single", "같은 묶음")]
    where = {1: "train2017", 2: "val2017", 3: "train2017", 4: "train2017"}
    recs, aux = LV.build_records(sel, where)
    assert len(recs) == 6 and recs[0]["qid"] == "live-obj-00000-y" and recs[1]["answer"] == "No"
    assert recs[0]["image_paths"][1] == "val2017/000000000002.jpg" and recs[0]["N"] == 4
    assert recs[0]["question"] == "Is there a zebra in each of image 1 and image 3? Please answer with Yes or No."
    a = aux[0]
    assert a["image_ids"] == [1, 3] and a["N"] == 2 and a["qtype"] == "forall_yes"
    assert a["single_prompt"] == "Is there a zebra in the image? Please answer with Yes or No."
    assert aux[4]["image_ids"] == [2] and recs[0]["cluster"] == recs[4]["cluster"] == "1-2-3-4"


# ------------------------------------------------------------------ 공통 집계
def test_common_report(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    recs = []
    for k in range(12):
        for ans in ("Yes", "No"):
            recs.append(dict(qid=f"q{k}{ans[0]}", answer=ans, family="forall" if k < 6 else "exists", task="objects",
                             cluster=f"c{k // 3}"))
    Q = pd.DataFrame(recs).set_index("qid")
    raw = tmp_path / "raw"
    raw.mkdir()
    yes = (Q.answer == "Yes").to_numpy()
    pd.DataFrame(dict(qid=Q.index, m=np.where(yes, 1.0, 0.5) + rng.normal(0, .01, len(Q)))).to_csv(raw / "live_e1_t.csv", index=False)
    pd.DataFrame(dict(qid=Q.index, m=np.where(yes, 2.0, -2.0), m_mean=0.0)).to_csv(raw / "live_m1_agg_t.csv", index=False)
    pd.DataFrame(dict(qid=Q.index, m=np.where(yes, 1.0, -1.0))).to_csv(raw / "live_s1_B_t_both_m1min.csv", index=False)
    M = BC.find_methods(str(raw), "t", "live")
    assert list(M) == ["바닐라", "m1-평균", "m1-규칙", "M1-Min 학생"]
    T = BC.run_subsets({"forall": Q[Q.family == "forall"], "exists": Q[Q.family == "exists"]}, M, nb=20)
    txt = BC.save(T, str(tmp_path / "ana"), "t", "시험", list(M))
    assert "forall" in txt and (tmp_path / "ana" / "metrics_t.csv").exists()
    E = T["errors"]
    assert E[(E.subset == "forall") & (E.cat == "B")].n.iloc[0] == 6         # 바닐라는 정답 No 를 모두 Yes 로
    C = T["correction"]
    assert C[(C.subset == "forall") & (C.method == "M1-Min 학생") & (C.metric == "fix_B")].value.iloc[0] == 1.0


@pytest.mark.parametrize("mod", [VH, LV])
def test_committed(mod):
    qp = Path(mod.OUT_DIR) / mod.QFILE
    if not qp.exists():
        pytest.skip(f"{qp} 없음")
    assert mod.check() == []
    Q = [json.loads(l) for l in open(qp)]
    assert len({q["qid"] for q in Q}) == len(Q)
