"""단계별 추론 대조 (src/cot_eval.py): 글 만들기·읽기는 모델 없이, 점수 자리는 작은 무작위 모델로 CPU 에서 확인."""
import json
import math

import pytest

from src import cot_eval as C


def q(qtype="forall_no", n=4, present=(0, 1, 3), cls="dog"):
    word = "all" if qtype.startswith("forall") else "any of the"
    return dict(qid=f"t-{qtype}-{n}", pair_id="p0", cls=cls, N=n, qtype=qtype,
                question=f"Is there a {cls} in {word} {n} images? Please answer with Yes or No.",
                answer={"forall_yes": "Yes", "forall_no": "No", "exists_yes": "Yes", "exists_no": "No"}[qtype],
                image_ids=list(range(n)), present_positions=list(present),
                absent_positions=[k for k in range(n) if k not in present])


def test_user_text_keeps_original_question():
    x = q()
    assert C.user_text("D", x) == x["question"]                      # D 는 기존 run_eval 과 같은 글
    assert C.user_text("R", x) == ("Is there a dog in all 4 images? Answer Yes only if every image contains a dog. "
                                   "If at least one image does not contain a dog, answer No. Please answer with Yes or No.")
    assert C.user_text("Z", x) == ("Is there a dog in all 4 images? Think step by step, then end with "
                                   "'Final answer: Yes' or 'Final answer: No'.")
    s = C.user_text("S", x)
    assert s.startswith("Is there a dog in all 4 images? Examine each image independently.")
    assert "'Image k: Present' or 'Image k: Absent' for whether it contains a dog" in s and s.endswith("'Final answer: No'.")
    assert C.user_text("O", x) == s == C.user_text("F", x) == C.user_text("SL", x)
    assert C.user_text("SR", x) == s + " " + C.RULE["forall"].format(obj="dog")
    e = q("exists_yes", present=(2,))
    assert "in any of the 4 images?" in C.user_text("R", e) and "Answer Yes if at least one image contains a dog." in C.user_text("R", e)
    with pytest.raises(ValueError):
        C.base_question(dict(x, question="Is there a dog in all 4 images?"))


def test_injected_oracle_and_counterfactual():
    x = q("forall_no", present=(0, 1, 3))
    body, ans, pos = C.injected("O", x)
    assert body == "Image 1: Present\nImage 2: Present\nImage 3: Absent\nImage 4: Present\nFinal answer:" and ans == "No" and pos == -1
    body, ans, pos = C.injected("F", x)                               # 반례 줄만 Present 로 -> 글은 Yes
    assert pos == 2 and ans == "Yes" and body.count("Present") == 4
    y = q("forall_yes", present=(0, 1, 2, 3))
    body, ans, pos = C.injected("F", y)                               # 한 줄만 Absent 로 -> 글은 No
    assert ans == "No" and body.count("Absent") == 1 and 0 <= pos < 4
    assert C.injected("F", y) == C.injected("F", y)                   # 문항마다 고정된 난수
    assert C.injected("F", q("exists_yes", present=(1,)))[1:] == ("No", 1)
    body, ans, pos = C.injected("F", q("exists_no", present=()))
    assert ans == "Yes" and body.count("Present") == 1


def test_parse_verdicts_and_final():
    t = "Image 1: Present\nimage 2 : absent\nImage 3: Present\nFinal answer: No"
    v = C.parse_verdicts(t, 3)
    assert v == dict(n_lines=3, format_ok=True, verdicts=[True, False, True])
    assert C.parse_verdicts("Image 1: Present\nImage 3: Absent", 3) == dict(n_lines=2, format_ok=False, verdicts=[True, None, False])
    assert C.parse_verdicts("Image 1: Present\nImage 1: Absent\nImage 2: Absent", 2)["format_ok"] is False   # 번호 중복
    body, ans, fail = C.split_final(t)
    assert body.endswith("Final answer:") and ans == "No" and fail is False
    body, ans, fail = C.split_final("Image 1: Present\nImage 2: Absent\n")
    assert body == "Image 1: Present\nImage 2: Absent\nFinal answer:" and ans is None and fail is True
    assert C.split_final("… so the final answer: yes.")[1] == "Yes"
    assert C.parse_answer(" Yes") == "Yes" and C.parse_answer("no.") == "No" and C.parse_answer("maybe") is None


def test_summarize_verdicts():
    x = q("forall_no", present=(0, 1, 3))
    s = C.summarize_verdicts(x, "Image 1: Present\nImage 2: Present\nImage 3: Present\nImage 4: Present\nFinal answer:")
    assert s["verdict_format_ok"] == 1 and s["verdict_acc"] == 0.75 and s["implied_answer"] == "Yes"
    assert json.loads(s["verdicts"]) == [True, True, True, True]
    s = C.summarize_verdicts(x, "nothing useful")
    assert s["verdict_format_ok"] == 0 and math.isnan(s["verdict_acc"]) and s["implied_answer"] is None
    e = q("exists_no", present=())
    assert C.summarize_verdicts(e, "Image 1: Absent\nImage 2: Absent\nImage 3: Absent\nImage 4: Present")["implied_answer"] == "Yes"


def test_final_answer_token_has_leading_space():
    """'Final answer:' 다음 토큰은 공백이 붙은 변형이다 (Qwen 계열 토크나이저). 점수 정의의 근거."""
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-3B-Instruct", local_files_only=True).tokenizer
    except Exception as e:
        pytest.skip(f"processor not cached: {type(e).__name__}")
    for w in ("Yes", "No"):
        ids = tok("Final answer: " + w, add_special_tokens=False).input_ids
        assert tok.decode(ids[-1:]) == " " + w and tok(" " + w, add_special_tokens=False).input_ids == ids[-1:]
        assert ids[:-1] == tok("Final answer:", add_special_tokens=False).input_ids


def test_scores_with_tiny_model():
    pytest.importorskip("torch")
    from PIL import Image

    from tests.tiny_qwen import make_tiny_vlm
    vlm = make_tiny_vlm(attn_impl="sdpa")
    imgs = [Image.new("RGB", (96, 72), c) for c in ("red", "green", "blue")]
    x = q("forall_no", n=3, present=(0, 2))
    ly, ln = vlm.get_yes_no_logits(vlm.build_inputs(imgs, x["question"]))
    d = C.run_item(vlm, x, imgs, "D")
    assert d["m"] == pytest.approx(ly - ln, abs=1e-5) and d["m"] == d["m_nospace"]       # D 는 기존 점수와 같다
    o, f = C.run_item(vlm, x, imgs, "O"), C.run_item(vlm, x, imgs, "F")
    assert o["text_answer"] == "No" and f["text_answer"] == "Yes" and f["flipped_pos"] == 1
    assert o["m"] == o["m_space"] and math.isfinite(o["m"]) and o["m"] != f["m"]            # 써 넣은 글이 다르면 점수가 다르다
    assert o["n_input_tokens"] > d["n_input_tokens"] and o["verdict_acc"] == 1.0
    s = C.run_item(vlm, x, imgs, "S")                                                       # 무작위 모델: 형식 실패 경로까지 돈다
    assert set(C.COLUMNS) >= set(s) and 0 < s["n_gen_tokens"] <= 8 * 3 + 24 and math.isfinite(s["m"])
    assert s["format_fail"] in (0, 1) and isinstance(s["gen_text"], str)
    z = C.run_item(vlm, x, imgs, "Z")
    assert z["n_gen_tokens"] <= C.Z_MAX_NEW and math.isfinite(z["m"])
    vlm.image_labels = True                                                                 # SL: 사진 앞에 번호
    assert "Image 1: " in vlm.chat_text(3, C.user_text("SL", x)) and math.isfinite(C.run_item(vlm, x, imgs, "SL")["m"])
