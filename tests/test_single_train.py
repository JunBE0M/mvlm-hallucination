"""src/single_train.py: 단일 사진 학생의 학습 재료 (docs/single_image_control.md). CPU, 모델 없음."""
import json
import os
import random

import pandas as pd
import pytest

from src import distill as D
from src import single_train as ST
from src.data import read_jsonl, write_jsonl
from src.per_image import SINGLE_TEMPLATE

REAL_Q = "data/splits/coco2017_seed1/train.jsonl"
REAL_SINGLE = "results/coco2017_custom/raw/m1/coco2017_s1_m1_single_train_qwen7b.csv"


def make_questions(n_per_cell=3, seed=0):
    """실제 분할과 같은 구조: forall_yes 전부 있음 / forall_no 한 장 없음 / exists_yes 한 장 있음 / exists_no 전부 없음."""
    rng = random.Random(seed)
    qs, img = [], 1000
    for cls in ("cat", "teddy bear"):
        for N in (2, 4):
            for qtype in ("forall_yes", "forall_no", "exists_yes", "exists_no"):
                for k in range(n_per_cell):
                    odd = rng.randrange(N)
                    present = {"forall_yes": list(range(N)), "forall_no": [p for p in range(N) if p != odd],
                               "exists_yes": [odd], "exists_no": []}[qtype]
                    ids = list(range(img, img + N)); img += N
                    qs.append({"qid": f"{cls}_N{N}_{qtype}_{k:04d}", "cls": cls, "N": N, "qtype": qtype,
                               "answer": "Yes" if qtype.endswith("yes") else "No", "image_ids": ids,
                               "image_paths": [f"train2017/{i:012d}.jpg" for i in ids], "present_positions": present,
                               "absent_positions": [p for p in range(N) if p not in present], "split": "train"})
    return qs


def scores(qs, seed=0):
    rng = random.Random(seed)
    return {ST.image_key(q["cls"], i): rng.uniform(-8, 8) for q in qs for i in q["image_ids"]}


def test_exp_is_one_question_per_image_slot():
    qs = make_questions()
    items = ST.single_items(qs, "exp", seed=1)
    assert len(items) == sum(q["N"] for q in qs)
    assert len({it["qid"] for it in items}) == len(items)
    by_src = {q["qid"]: q for q in qs}
    for it in items:
        q, pos = by_src[it["src_qid"]], it["src_pos"]
        present = pos in q["present_positions"]
        assert it["N"] == 1 and it["image_ids"] == [q["image_ids"][pos]] and it["image_paths"] == [q["image_paths"][pos]]
        assert it["answer"] == ("Yes" if present else "No") and it["qtype"] == ("single_yes" if present else "single_no")
        assert it["question"] == SINGLE_TEMPLATE.format(obj=q["cls"])
        assert it["key"] == ST.image_key(q["cls"], q["image_ids"][pos]) and " " not in it["key"].split("|")[0]
        assert D.family(it["qtype"]) == "exists"          # 학습 루프가 (exists, 1) 묶음 하나로 다룬다
    assert sum(it["answer"] == "Yes" for it in items) * 2 == len(items)     # 설계상 사진 자리의 절반이 객체 있음


def test_cnt_is_one_slot_per_question_and_seeded():
    qs = make_questions(n_per_cell=20)
    a, b, c = (ST.single_items(qs, "cnt", seed=s) for s in (1, 1, 2))
    assert len(a) == len(qs) and [it["src_qid"] for it in a] == [q["qid"] for q in qs]
    assert a == b                                          # 같은 seed -> 같은 추첨
    assert [it["src_pos"] for it in a] != [it["src_pos"] for it in c]
    assert all(0 <= it["src_pos"] < it["src_N"] for it in a)
    order = ST.single_items(list(reversed(qs)), "cnt", seed=1)              # 추첨이 문항 순서에 의존하지 않는다
    assert {it["qid"] for it in order} == {it["qid"] for it in a}


def test_unknown_kind():
    with pytest.raises(ValueError, match="unknown kind"):
        ST.single_items(make_questions(), "nope", seed=1)


def test_teacher_rows_require_every_score():
    qs = make_questions()
    items = ST.single_items(qs, "exp", seed=1)
    sm = scores(qs)
    rows = ST.teacher_rows(items, sm)
    assert [r["qid"] for r in rows] == [it["qid"] for it in items]
    assert all(json.loads(r["m_list"]) == [r["m_full"]] == [sm[r["key"]]] for r in rows)
    sm.pop(items[0]["key"])
    with pytest.raises(ValueError, match="단일 사진 점수가 없는"):
        ST.teacher_rows(items, sm)


@pytest.mark.parametrize("kind,G", [("exp", 40), ("cnt", 8)])
def test_cli_output_feeds_distill_unchanged(tmp_path, kind, G):
    """만든 두 파일이 distill.teacher_table / make_groups 를 그대로 통과하고 묶음이 (exists, 1) 뿐이다."""
    qs = make_questions(n_per_cell=10)
    write_jsonl(qs, tmp_path / "train.jsonl")
    sm = scores(qs)
    pd.DataFrame([{"key": k, "m": v} for k, v in sm.items()]).to_csv(tmp_path / "single.csv", index=False)
    ST.main(["--train_q", str(tmp_path / "train.jsonl"), "--single", str(tmp_path / "single.csv"), "--kind", kind,
             "--seed", "1", "--out_q", str(tmp_path / "q.jsonl"), "--out_teacher", str(tmp_path / "t.csv")])
    T, tq, stats = D.teacher_table(tmp_path / "t.csv", tmp_path / "q.jsonl")
    n = sum(q["N"] for q in qs) if kind == "exp" else len(qs)
    assert len(T) == n == len(tq) and set(T.fam) == {"exists"} and set(T.N) == {1} and set(stats) == {"exists"}
    groups = D.make_groups(T, G, random.Random(1))
    assert {(f, N) for f, N, _ in groups} == {("exists", 1)}
    assert sum(len(ids) for _, _, ids in groups) >= n - 1 and len(groups) == -(-n // G) - (1 if n % G == 1 else 0)
    for i in T.index:                                      # 학습 루프가 읽는 필드
        q = tq[T.qid[i]]
        assert q["answer"] in ("Yes", "No") and len(q["image_paths"]) == 1 and q["question"]


@pytest.mark.skipif(not (os.path.exists(REAL_Q) and os.path.exists(REAL_SINGLE)), reason="seed 1 train 문항·M1 결과 없음")
def test_real_seed1_counts(tmp_path):
    """docs/single_image_control.md 2절·4절의 수: 16,000 (8,000 / 8,000), 11,033 쌍, 400 step."""
    qs = read_jsonl(REAL_Q)
    S = pd.read_csv(REAL_SINGLE).drop_duplicates("key")
    sm = dict(zip(S.key, S.m.astype(float)))
    exp, cnt = ST.single_items(qs, "exp", 1), ST.single_items(qs, "cnt", 1)
    assert len(exp) == 16000 and sum(it["answer"] == "Yes" for it in exp) == 8000
    assert len({it["key"] for it in exp}) == 11033
    assert len(cnt) == 3200 and 1500 <= sum(it["answer"] == "Yes" for it in cnt) <= 1700
    assert all(it["image_paths"][0].startswith("train2017/") for it in exp)
    train_images = {p for q in qs for p in q["image_paths"]}
    assert {it["image_paths"][0] for it in exp} == train_images and {it["image_paths"][0] for it in cnt} <= train_images
    for items, G in ((exp, 40), (cnt, 8)):
        pd.DataFrame(ST.teacher_rows(items, sm), columns=ST.TEACHER_COLS).to_csv(tmp_path / "t.csv", index=False)
        write_jsonl(items, tmp_path / "q.jsonl")
        T, _, _ = D.teacher_table(tmp_path / "t.csv", tmp_path / "q.jsonl")
        assert len(D.make_groups(T, G, random.Random(1))) == 400       # b 와 같은 step 수 -> 같은 lr 스케줄
