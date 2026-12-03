"""src/bench_mih.py: MIHBench Existence 변환·부분집합·집계 (docs/mihbench_students.md). CPU, 모델 없음."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import bench_mih as BM
from src.data import load_coco_index, write_jsonl

CATS = {1: "cat", 2: "zebra", 3: "umbrella", 4: "cake"}
VAL = {1: [2], 2: [2], 3: [3], 4: [1]}                 # val2017 사진 id -> 범주 id
TRAIN = {11: [2], 12: [2], 13: [3], 14: [1], 15: [4]}   # train2017
TRAIN20, UNSEEN5 = ["cat", "zebra", "umbrella"], ["cake"]


def _ann(path, imgs):
    anns = [dict(id=k * 10 + c, image_id=i, category_id=c, bbox=[0, 0, 10, 10]) for k, (i, cs) in enumerate(imgs.items())
            for c in cs]
    json.dump(dict(images=[dict(id=i, file_name=f"{i:012d}.jpg", width=100, height=100) for i in imgs],
                   categories=[dict(id=k, name=v) for k, v in CATS.items()], annotations=anns), open(path, "w"))


def _q(qid, label, obj, ids, err=False, an=False):
    art = "an" if an else "a"
    text = f"Is there {art} {obj}{' in the imange?' if err else ''} in all {len(ids)} images?"
    return dict(question_id=qid, label=label, text=text, num_images=len(ids),
                image_list=[f"COCO_val2014_{i:012d}.jpg" for i in ids])


QS = {
    "random": [_q(1, "yes", "zebra", [1, 2, 11]),             # 모두 있음 -> 일치
               _q(2, "no", "zebra", [3, 4, 13]),               # 세 장 모두 없음 -> 일치
               _q(3, "yes", "umbrella", [3, 13, 1], err=True, an=True),  # 문장 오류, 한 장 없음
               _q(4, "yes", "zebra", [1, 2, 3])],              # 공식 yes 인데 COCO 로는 한 장 없음 -> 불일치
    "popular": [_q(1, "yes", "zebra", [1, 2, 11]),             # random 1번과 같은 문항
                _q(2, "no", "cat", [4, 14, 1])],               # 한 장 없음, 일치 (popular 라 single_cx 아님)
    "adversarial": [_q(1, "yes", "zebra", [1, 2, 11]),         # 분할 사이 중복이지만 adversarial 안에서는 처음
                    _q(2, "no", "zebra", [1, 2, 3]),           # 정확히 한 장 없음 -> single_cx
                    _q(3, "no", "zebra", [1, 2, 3]),           # adversarial 안의 중복
                    _q(4, "no", "zebra", [1, 3, 4]),           # 두 장 없음
                    _q(5, "no", "cake", [15, 1, 2])],          # 두 장 없음, 처음 보는 클래스
}


@pytest.fixture()
def env(tmp_path):
    ann = tmp_path / "ann"
    ann.mkdir()
    _ann(ann / "instances_val2017.json", VAL)
    _ann(ann / "instances_train2017.json", TRAIN)
    src = tmp_path / "Questions"
    for sp, rel in BM.EXIST_FILES.items():
        p = src / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("".join(json.dumps(q) + "\n" for q in QS[sp]))
    idx = {sp: load_coco_index(ann / f"instances_{sp}.json") for sp in BM.COCO_SPLITS}
    recs = BM.convert_records(str(src), idx, TRAIN20, UNSEEN5)
    return dict(tmp=tmp_path, src=src, idx=idx, recs={r["qid"]: r for r in recs}, order=[r["qid"] for r in recs])


def test_parse_text():
    assert BM.parse_text("Is there a zebra in all 3 images?") == ("zebra", False, 3)
    assert BM.parse_text("Is there a teddy bear in all 3 images?") == ("teddy bear", False, 3)
    assert BM.parse_text("Is there an umbrella in the imange? in all 3 images?") == ("umbrella", True, 3)
    with pytest.raises(ValueError):
        BM.parse_text("Are there the same number of cats in image 1 and image 2?")


def test_fields(env):
    R = env["recs"]
    assert env["order"][:4] == ["mih-ran-0001", "mih-ran-0002", "mih-ran-0003", "mih-ran-0004"]
    r = R["mih-ran-0001"]
    assert r["question"] == "Is there a zebra in all 3 images? Please answer with Yes or No."
    assert (r["qtype"], r["answer"], r["N"], r["cls"]) == ("forall_yes", "Yes", 3, "zebra")
    assert r["image_paths"] == ["val2017/000000000001.jpg", "val2017/000000000002.jpg", "train2017/000000000011.jpg"]
    assert r["present_positions"] == [0, 1, 2] and r["absent_positions"] == []
    a = R["mih-adv-0004"]
    assert (a["qtype"], a["answer"], a["present_positions"], a["absent_positions"]) == ("forall_no", "No", [0], [1, 2])
    assert a["area_ratios"][0] == pytest.approx(0.01) and a["area_ratios"][1:] == [0.0, 0.0]
    e = R["mih-ran-0003"]
    assert e["text_error"] and e["cls"] == "umbrella" and e["question_orig"].endswith("in all 3 images?")
    assert R["mih-adv-0005"]["cls_group"] == "unseen5" and R["mih-ran-0001"]["cls_group"] == "train20"


def test_subsets(env):
    R = env["recs"]
    lc = {q for q, r in R.items() if r["label_consistent"]}
    sx = {q for q, r in R.items() if r["single_cx"]}
    assert lc == {"mih-ran-0001", "mih-ran-0002", "mih-pop-0002", "mih-adv-0002", "mih-adv-0004", "mih-adv-0005"}
    assert sx == {"mih-adv-0001", "mih-adv-0002"}
    assert not R["mih-ran-0004"]["coco_agree"] and R["mih-ran-0004"]["coco_n_absent"] == 1
    assert not R["mih-pop-0001"]["first_all"] and R["mih-pop-0001"]["first_split"]
    assert not R["mih-adv-0003"]["first_split"]
    again = BM.assign_subsets([dict(r) for r in R.values()])
    assert [a["single_cx"] for a in again] == [r["single_cx"] for r in R.values()]


def test_errors(env):
    idx = env["idx"]
    bad = env["tmp"] / "Bad"
    for sp, rel in BM.EXIST_FILES.items():
        p = bad / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(_q(1, "yes", "zebra", [1, 2, 11])) + "\n")
    p = bad / BM.EXIST_FILES["random"]
    for q, err in [(_q(1, "yes", "giraffe", [1, 2, 11]), KeyError),      # COCO 범주가 아님
                   (_q(1, "yes", "zebra", [1, 2, 99]), KeyError),         # 주석에 없는 사진
                   (_q(1, "maybe", "zebra", [1, 2, 11]), ValueError)]:
        p.write_text(json.dumps(q) + "\n")
        with pytest.raises(err):
            BM.convert_records(str(bad), idx, TRAIN20, UNSEEN5)
    q = _q(1, "yes", "zebra", [1, 2, 11])
    q["num_images"] = 2
    p.write_text(json.dumps(q) + "\n")
    with pytest.raises(ValueError):
        BM.convert_records(str(bad), idx, TRAIN20, UNSEEN5)


def test_metrics():
    yes = np.array([1, 1, 1, 0, 0, 0, 0], bool)
    m = np.array([2.0, -1.0, 3.0, 1.0, -2.0, -3.0, -0.5])
    r = BM.metrics(m, yes)
    assert r["hit"] == pytest.approx(2 / 3) and r["fy"] == pytest.approx(1 / 4)
    assert r["acc"] == pytest.approx(5 / 7) and r["yes_ratio"] == pytest.approx(3 / 7)
    assert r["bacc"] == pytest.approx((2 / 3 + 3 / 4) / 2)
    # AUC: Yes 점수 (2, −1, 3) 와 No 점수 (1, −2, −3, −0.5) 의 12쌍 중 Yes 가 큰 쌍 10개
    assert r["auc"] == pytest.approx(10 / 12)
    assert np.isnan(BM.auc([1.0, 2.0], [True, True]))


def test_error_categories_and_correction():
    ok_v = np.array([1, 0, 0, 1, 0, 0], bool)
    ok_1 = np.array([1, 1, 0, 0, 1, 0], bool)
    cat = BM.error_categories(ok_v, ok_1)
    assert list(cat) == ["A", "B", "C", "D", "B", "C"]
    yes = np.array([1, 0, 1, 0, 1, 0], bool)
    ok_s = np.array([1, 1, 0, 0, 0, 1], bool)
    r = BM.correction_rates(ok_s, cat, yes)
    assert r["fix_B"] == pytest.approx(0.5) and r["fix_B_no"] == 1.0 and r["fix_B_yes"] == 0.0
    assert r["fix_C"] == pytest.approx(0.5) and r["damage"] == pytest.approx(0.5)


def _raw(path, qids, m, extra=None):
    d = pd.DataFrame(dict(qid=qids, m=m, **(extra or {})))
    d.to_csv(path, index=False)


def test_report_end_to_end(env):
    tmp, R = env["tmp"], env["recs"]
    qpath = tmp / "q.jsonl"
    write_jsonl(list(R.values()), qpath)
    raw = tmp / "raw"
    raw.mkdir()
    qids = list(R)
    yes = np.array([R[q]["answer"] == "Yes" for q in qids])
    rng = np.random.default_rng(0)
    v = np.where(yes, 1.0, 0.5) + rng.normal(0, 0.1, len(qids))        # 바닐라: No 도 대부분 Yes 쪽 (거짓 Yes)
    m1 = np.where(yes, 2.0, -2.0)                                         # m1-min: 모두 맞음
    _raw(raw / "mih_e1_t.csv", qids, v)
    _raw(raw / "mih_m1_agg_t.csv", qids, m1, dict(m_min=m1, m_mean=m1 / 2, m_max=m1))
    _raw(raw / "mih_s1_B_t_both_m1min.csv", qids, np.where(yes, 1.0, -1.0))
    _raw(raw / "mih_s2_B_t_both.csv", qids, v)
    _raw(raw / "mih_dab_a0.5_t.csv", qids, v)
    M = BM.find_methods(str(raw), "t")
    assert list(M) == ["바닐라", "DAB α=0.5", "m1-평균", "m1-min", "M2-Min 학생 (b) (seed 2)", "M1-Min 학생"]
    out = tmp / "ana"
    txt = BM.report("t", str(raw), str(qpath), str(out), nb=30)
    assert "single_cx" in txt and "오류 분해" in txt
    Mt = pd.read_csv(out / "metrics_t.csv")
    s = Mt[(Mt.subset == "official") & (Mt.method == "M1-Min 학생")].set_index("metric").value
    assert s["acc"] == 1.0 and s["auc"] == 1.0
    vv = Mt[(Mt.subset == "official") & (Mt.method == "바닐라")].set_index("metric").value
    assert vv["fy"] == 1.0 and vv["hit"] == 1.0                       # 모든 문항을 Yes 로
    E = pd.read_csv(out / "errors_t.csv")
    e = E[E.subset == "official"].set_index("cat").n
    assert e["B"] == int((~yes).sum()) and e["A"] == int(yes.sum()) and e["C"] == 0
    C = pd.read_csv(out / "correction_t.csv")
    c = C[(C.subset == "official") & (C.method == "M1-Min 학생")].set_index("metric").value
    assert c["fix_B"] == 1.0 and c["damage"] == 0.0
    D = pd.read_csv(out / "diff_t.csv")
    d = D[(D.subset == "official") & (D.method == "M1-Min 학생") & (D.ref == "바닐라") & (D.metric == "acc")]
    assert d["diff"].iloc[0] == pytest.approx(1.0 - float(yes.mean()))
    G = pd.read_csv(out / "groups_t.csv")
    assert set(G[G.subset == "official"].group) == {"random", "popular", "adversarial"}


REAL = Path(BM.OUT_DIR) / BM.QFILE


@pytest.mark.skipif(not REAL.exists(), reason="data/mih/existence.jsonl 이 없음 (python -m src.bench_mih convert)")
def test_committed_questions():
    D = pd.DataFrame([json.loads(l) for l in open(REAL)])
    assert len(D) == 2400 and (D.answer == "Yes").sum() == 1200 and D.qid.is_unique
    assert set(D.mih_split.value_counts()) == {800} and (D.N == 3).all()
    assert D.question.str.endswith(BM.SUFFIX).all()
    assert all(p.split("/")[0] in ("train2017", "val2017") for ps in D.image_paths for p in ps)
    sx = D[D.single_cx]
    assert (sx.mih_split == "adversarial").all() and set(sx[sx.answer == "No"].coco_n_absent) == {1}
    assert set(sx[sx.answer == "Yes"].coco_n_absent) == {0}
    if os.path.isdir(BM.SPLIT_ROOT):
        assert BM.check() == []
