"""src/distill.py teacher 규칙 (docs/b_controls.md): m2min(기존 B) / m2mean / gt / m1min / m1mean. CPU, 모델 없음."""
import json
import random

import numpy as np
import pandas as pd
import pytest

from src import distill as D
from src.data import write_jsonl


M1_RULES = ("m1min", "m1mean")      # M1 집계 csv (--teacher_m1) 가 필요한 규칙


def make_case(tmp_path, n=48, seed=0):
    rng = random.Random(seed)
    qs, rows, m1 = [], [], []
    for k in range(n):
        qtype = ["forall_yes", "forall_no", "exists_yes", "exists_no"][k % 4]
        N = [2, 4, 6, 8][(k // 4) % 4]
        qid = f"q{k:03d}"
        answer = "Yes" if qtype.endswith("yes") else "No"
        qs.append({"qid": qid, "qtype": qtype, "N": N, "answer": answer})
        ml = [round(rng.uniform(-5, 5), 3) for _ in range(N)]
        rows.append({"qid": qid, "qtype": qtype, "N": N, "answer": answer, "m_list": json.dumps(ml),
                     "m_full": rng.uniform(-3, 3)})
        m1.append({"qid": qid, "m_min": rng.uniform(-5, 0), "m_max": rng.uniform(0, 5), "m_mean": rng.uniform(-2, 2)})
    rows.append({"qid": "not_in_train", "qtype": "forall_yes", "N": 2, "answer": "Yes", "m_list": "[1.0, 2.0]",
                 "m_full": 0.0})                                            # 학습 문항 파일에 없는 행은 빠져야 함
    rng.shuffle(rows)                                                       # teacher csv 순서 = 서버 실행 순서
    write_jsonl(qs, tmp_path / "train.jsonl")
    pd.DataFrame(rows).to_csv(tmp_path / "teacher.csv", index=False)
    pd.DataFrame(m1).to_csv(tmp_path / "m1_agg.csv", index=False)
    return tmp_path / "teacher.csv", tmp_path / "train.jsonl", tmp_path / "m1_agg.csv", {q["qid"]: q for q in qs}, m1


def table(case, rule):
    teacher, train_q, m1_path, _, _ = case
    return D.teacher_table(teacher, train_q, rule, m1_path if rule in M1_RULES else None)[0]


def test_m2min_default_matches_previous_rule(tmp_path):
    case = make_case(tmp_path)
    T, _, stats = D.teacher_table(case[0], case[1])                       # 기본값 = m2min
    old = [min(v) if f == "forall" else max(v) for v, f in zip(T.m_list, T.fam)]   # 수정 전 teacher_table 의 식
    assert T.t.tolist() == old
    assert "not_in_train" not in set(T.qid) and len(T) == 48
    for f, g in T.groupby("fam"):
        assert abs(g.z_t.mean()) < 1e-9 and abs(g.z_t.std() - 1) < 1e-9
        assert stats[f]["mu_b"] == pytest.approx(g.m_full.mean())


def test_m2mean_changes_only_forall_operator(tmp_path):
    case = make_case(tmp_path)
    a, b = table(case, "m2min"), table(case, "m2mean")
    fa = a.fam == "forall"
    assert np.allclose(b.t[fa], [np.mean(v) for v in a.m_list[fa]])
    assert b.t[~fa].tolist() == a.t[~fa].tolist()                          # ∃ 는 max 그대로


def test_gt_uses_answers(tmp_path):
    case = make_case(tmp_path)
    T = table(case, "gt")
    qs = case[3]
    assert T.t.tolist() == [1.0 if qs[q]["answer"] == "Yes" else -1.0 for q in T.qid]
    for _, g in T.groupby("fam"):
        assert set(np.sign(g.z_t)) == {-1.0, 1.0}


def test_m1min_reads_m1_agg_by_qid(tmp_path):
    case = make_case(tmp_path)
    T = table(case, "m1min")
    m1 = {r["qid"]: r for r in case[4]}
    want = [m1[q]["m_min"] if f == "forall" else m1[q]["m_max"] for q, f in zip(T.qid, T.fam)]
    assert np.allclose(T.t, want, rtol=0, atol=1e-12)                      # csv 왕복 오차만 허용


def test_m1mean_changes_only_forall_operator(tmp_path):
    """m1min 과 증거(M1 집계)는 같고 ∀ 만 m_mean. ∃ 는 m_max 그대로."""
    case = make_case(tmp_path)
    a, b = table(case, "m1min"), table(case, "m1mean")
    m1 = {r["qid"]: r for r in case[4]}
    fa = a.fam == "forall"
    assert np.allclose(b.t[fa], [m1[q]["m_mean"] for q in b.qid[fa]], rtol=0, atol=1e-12)
    assert b.t[~fa].tolist() == a.t[~fa].tolist()
    assert not np.allclose(b.t[fa], a.t[fa])


@pytest.mark.parametrize("rule", M1_RULES)
def test_m1_rules_require_complete_file(tmp_path, rule):
    case = make_case(tmp_path)
    with pytest.raises(ValueError, match="teacher_m1"):
        D.teacher_table(case[0], case[1], rule, None)
    pd.read_csv(case[2]).iloc[1:].to_csv(case[2], index=False)            # 한 문항 누락
    with pytest.raises(ValueError, match="M1 점수가 없는"):
        table(case, rule)


def test_unknown_rule(tmp_path):
    case = make_case(tmp_path)
    with pytest.raises(ValueError, match="unknown teacher_rule"):
        D.teacher_table(case[0], case[1], "nope")


def test_same_questions_and_batches_for_every_rule(tmp_path):
    """규칙만 다르고 학습 문항·순서·묶음(make_groups)·학생 정규화 기준은 같아야 b 와 비교가 깨끗하다."""
    case = make_case(tmp_path)
    ref, _, ref_stats = D.teacher_table(case[0], case[1])
    ref_groups = D.make_groups(ref, 8, random.Random(1))
    for rule in D.TEACHER_RULES:
        T, _, stats = D.teacher_table(case[0], case[1], rule, case[2] if rule in M1_RULES else None)
        assert T.qid.tolist() == ref.qid.tolist()
        assert D.make_groups(T, 8, random.Random(1)) == ref_groups
        for f in stats:
            assert (stats[f]["mu_b"], stats[f]["sd_b"]) == (ref_stats[f]["mu_b"], ref_stats[f]["sd_b"])


def test_cli_choices():
    assert D.TEACHER_RULES == ("m2min", "m2mean", "gt", "m1min", "m1mean")
    with pytest.raises(SystemExit):
        D.main(["train", "--model", "x", "--teacher", "t.csv", "--out_dir", "o", "--teacher_rule", "nope"])


# ------------------------------------------------------------------ loss ce (일반 SFT 기준선)
def test_answer_token_id():
    assert D.answer_token_id("Yes", 9454, 2753) == 9454
    assert D.answer_token_id("No", 9454, 2753) == 2753
    with pytest.raises(ValueError):
        D.answer_token_id("yes", 9454, 2753)


def test_answer_ce_is_full_vocab_nll():
    torch = pytest.importorskip("torch")
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(1000, generator=g).to(torch.bfloat16)          # 모델 lm_head 출력처럼 bf16
    for tgt in (3, 999):
        want = -torch.log_softmax(logits.float(), dim=-1)[tgt]
        assert torch.allclose(D.answer_ce(logits, tgt), want, atol=1e-6)
    x = torch.zeros(1000, requires_grad=True)                            # 그래디언트가 logits 로 흐름
    D.answer_ce(x, 5).backward()
    assert x.grad[5] < 0 and x.grad.sum().abs() < 1e-6


def test_loss_choices():
    assert D.LOSSES == ("mse", "rank", "both", "ce")
    with pytest.raises(SystemExit):
        D.main(["train", "--model", "x", "--teacher", "t.csv", "--out_dir", "o", "--loss", "nope"])
