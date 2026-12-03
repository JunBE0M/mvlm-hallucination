"""단계별 추론 대조 (docs/cot_prompt_control.md 9절). 조건 8개를 같은 문항에 적용한다.

    python -m src.cot_eval --model qwen2.5-vl-7b --cond S --questions data/splits/coco2017_seed1/test.jsonl \
        --out results/cot/raw/cot_s1_test_S_qwen7b.csv [--qtypes forall_yes forall_no] [--limit K] [--adapter DIR]

조건 (user 메시지는 사진 N장 뒤에 붙는다. Q = 문항의 질문에서 " Please answer with Yes or No." 를 뗀 문장)
  D   Q + " Please answer with Yes or No."                       생성 없음 (기존 run_eval 과 같은 입력·같은 점수)
  R   Q + 규칙 문장 + " Please answer with Yes or No."           생성 없음
  Z   Q + " Think step by step, then end with 'Final answer: Yes' or 'Final answer: No'."        자유 생성
  S   Q + " Examine each image independently. For each image, write 'Image k: Present' or 'Image k: Absent' …"   판정 N줄 생성
  SR  S + 규칙 문장                                              판정 N줄 생성
  SL  S + 사진마다 앞에 "Image k: " 번호                         판정 N줄 생성
  O   S 와 같은 user 메시지. 응답 자리에 COCO 주석대로 판정 N줄 + "Final answer:" 를 써 넣는다     생성 없음
  F   O 에서 한 줄만 사진과 반대로 써 넣는다                      생성 없음
점수
  - D·R: assistant 첫 토큰의 m = logit("Yes") − logit("No") (기존 정의).
  - 나머지: "Final answer:" 바로 다음 토큰의 m = logit(" Yes") − logit(" No") (공백이 붙은 변형. Qwen 계열 토크나이저에서
    "Final answer: Yes" 는 […, ":", " Yes"] 로 나뉜다. tests/test_cot_eval.py 에서 확인). 공백 없는 변형의 값도 함께 기록한다.
    생성 조건은 모델이 쓴 글을 "Final answer:" 까지 그대로 다시 넣어 그 자리의 logit 을 읽는다. 모델이 "Final answer:" 를
    쓰지 않았으면 형식 실패로 기록하고, 쓴 글 뒤에 "\nFinal answer:" 를 붙여 읽는다.
  - 생성 답: 모델이 "Final answer:" 뒤에 실제로 쓴 Yes/No (D·R·O·F 는 그 자리의 최상위 토큰).
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
import traceback

from .data import load_config, read_jsonl

CONDS = ("D", "R", "Z", "S", "SR", "SL", "O", "F")
GEN_CONDS = ("Z", "S", "SR", "SL")
SUFFIX = " Please answer with Yes or No."
RULE = {"forall": "Answer Yes only if every image contains a {obj}. If at least one image does not contain a {obj}, answer No.",
        "exists": "Answer Yes if at least one image contains a {obj}. If no image contains a {obj}, answer No."}
Z_TAIL = " Think step by step, then end with 'Final answer: Yes' or 'Final answer: No'."
S_TAIL = (" Examine each image independently. For each image, write 'Image k: Present' or 'Image k: Absent' "
          "for whether it contains a {obj}, then end with 'Final answer: Yes' or 'Final answer: No'.")
FINAL = "Final answer:"
Z_MAX_NEW = 128
META = ["qid", "pair_id", "cls", "N", "qtype", "answer", "image_ids", "present_positions", "absent_positions"]
COLUMNS = META + ["cond", "m", "m_space", "m_nospace", "top1_token", "gen_answer", "gen_correct", "format_fail", "gen_text",
                  "n_gen_tokens", "verdicts", "n_verdict_lines", "verdict_format_ok", "verdict_acc", "implied_answer",
                  "text_answer", "flipped_pos", "z_last_answer", "n_input_tokens", "sec", "model"]
_VERDICT = re.compile(r"image\s*(\d+)\s*:\s*(present|absent)", re.I)
_YESNO = re.compile(r"\b(yes|no)\b", re.I)


# ------------------------------------------------------------------ 글 만들기와 읽기 (모델 없이 테스트한다)
def family(q: dict) -> str:
    return q["qtype"].split("_")[0]


def base_question(q: dict) -> str:
    if not q["question"].endswith(SUFFIX):
        raise ValueError(f"{q['qid']}: 질문이 '{SUFFIX.strip()}' 로 끝나지 않음")
    return q["question"][: -len(SUFFIX)]


def user_text(cond: str, q: dict) -> str:
    base, rule = base_question(q), RULE[family(q)].format(obj=q["cls"])
    if cond == "D":
        return base + SUFFIX
    if cond == "R":
        return f"{base} {rule}{SUFFIX}"
    if cond == "Z":
        return base + Z_TAIL
    if cond in ("S", "SL", "O", "F"):
        return base + S_TAIL.format(obj=q["cls"])
    if cond == "SR":
        return f"{base}{S_TAIL.format(obj=q['cls'])} {rule}"
    raise ValueError(cond)


def verdict_lines(present: list[bool]) -> str:
    return "\n".join(f"Image {k + 1}: {'Present' if p else 'Absent'}" for k, p in enumerate(present))


def text_implies(fam: str, present: list[bool]) -> str:
    """판정 줄이 글자 그대로 뜻하는 답 (∀ 는 AND, ∃ 는 OR)."""
    return "Yes" if (all(present) if fam == "forall" else any(present)) else "No"


def injected(cond: str, q: dict) -> tuple[str, str, int]:
    """O·F 에서 응답 자리에 써 넣을 글, 그 글이 뜻하는 답, 뒤집은 자리 (O 는 −1)."""
    n, fam = q["N"], family(q)
    pres = [k in set(q["present_positions"]) for k in range(n)]
    pos = -1
    if cond == "F":   # 글이 뜻하는 답이 사진과 반대가 되도록 한 줄만 바꾼다
        rng = random.Random(f"cot|{q['qid']}")
        truth = text_implies(fam, pres)
        if fam == "forall":
            pos = rng.randrange(n) if truth == "Yes" else (q["absent_positions"][0] if len(q["absent_positions"]) == 1 else -1)
        else:
            pos = rng.randrange(n) if truth == "No" else (q["present_positions"][0] if len(q["present_positions"]) == 1 else -1)
        if pos < 0:
            raise ValueError(f"{q['qid']}: 한 줄만 바꿔서는 답이 뒤집히지 않는 문항 (반사실 주입 대상 아님)")
        pres[pos] = not pres[pos]
    return verdict_lines(pres) + "\n" + FINAL, text_implies(fam, pres), pos


def parse_verdicts(text: str, n: int) -> dict:
    """'Image k: Present|Absent' 줄을 읽는다. 형식이 맞으려면 1..N 이 한 번씩 나와야 한다."""
    found = [(int(k), v.lower() == "present") for k, v in _VERDICT.findall(text)]
    ks = [k for k, _ in found]
    ok = sorted(ks) == list(range(1, n + 1))
    by = {}
    for k, v in found:
        by.setdefault(k, v)          # 번호가 겹치면 처음 것
    return dict(n_lines=len(found), format_ok=ok, verdicts=[by.get(k) for k in range(1, n + 1)])


def parse_answer(text: str) -> str | None:
    m = _YESNO.search(text)
    return m.group(1).capitalize() if m else None


def split_final(gen: str) -> tuple[str, str | None, bool]:
    """생성문 -> ("Final answer:" 까지의 글, 그 뒤에 쓴 답, 형식 실패 여부)."""
    i = gen.lower().rfind(FINAL.lower())
    if i < 0:
        return gen.rstrip() + "\n" + FINAL, None, True
    return gen[: i + len(FINAL)], parse_answer(gen[i + len(FINAL):]), False


def summarize_verdicts(q: dict, text: str) -> dict:
    n, fam = q["N"], family(q)
    v = parse_verdicts(text, n)
    truth = [k in set(q["present_positions"]) for k in range(n)]
    got = [(a, b) for a, b in zip(v["verdicts"], truth) if a is not None]
    return dict(verdicts=json.dumps(v["verdicts"]), n_verdict_lines=v["n_lines"], verdict_format_ok=int(v["format_ok"]),
                verdict_acc=(sum(a == b for a, b in got) / len(got)) if got else float("nan"),
                implied_answer=text_implies(fam, v["verdicts"]) if v["format_ok"] else None)


# ------------------------------------------------------------------ 모델을 쓰는 부분
def encode(vlm, images, text: str):
    """chat template 을 적용한 글(text)과 사진을 모델 입력으로. src.models 의 build_inputs 와 같은 호출."""
    if hasattr(vlm, "_call_kw"):      # GenericVLM (Qwen3-VL, InternVL3, LLaVA-OneVision)
        imgs = [list(images)] if getattr(vlm, "family", "") == "llava_onevision" else list(images)
        inputs = vlm.processor(text=[text], images=imgs, return_tensors="pt", **vlm._call_kw)
    else:
        inputs = vlm.processor(text=[text], images=list(images), size=vlm.size, return_tensors="pt")
    return inputs.to(vlm.model.device)


def read_scores(vlm, logits) -> dict:
    at = vlm.answer_tokens
    top1 = int(logits.argmax())
    return dict(m_nospace=float(logits[at.yes]) - float(logits[at.no]),
                m_space=float(logits[at.variants[" Yes"]]) - float(logits[at.variants[" No"]]),
                top1_token=vlm.processor.tokenizer.decode([top1]))


def generate(vlm, inputs, max_new_tokens: int) -> tuple[str, int]:
    out = vlm.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None, top_k=None)
    new = out[0, inputs["input_ids"].shape[1]:]
    return vlm.processor.tokenizer.decode(new, skip_special_tokens=True), int(new.shape[0])


def run_item(vlm, q: dict, images, cond: str) -> dict:
    """한 문항 × 한 조건. images 는 PIL 사진 목록."""
    t0 = time.time()
    row = {c: q.get(c) for c in META}
    row.update(cond=cond, format_fail=0, n_gen_tokens=0, flipped_pos=-1)
    n = q["N"]
    prompt = vlm.chat_text(n, user_text(cond, q))        # generation prompt 까지 붙은 글
    if cond in ("D", "R"):
        inputs = encode(vlm, images, prompt)
        s = read_scores(vlm, vlm.forward_last_logits(inputs))
        m = s["m_nospace"]                                 # 기존 정의: assistant 첫 토큰의 Yes − No
    else:
        if cond in GEN_CONDS:
            gen, n_new = generate(vlm, encode(vlm, images, prompt), Z_MAX_NEW if cond == "Z" else 8 * n + 24)
            body, ans, fail = split_final(gen)
            row.update(gen_text=gen, n_gen_tokens=n_new, format_fail=int(fail), gen_answer=ans)
            if cond == "Z":
                found = _YESNO.findall(gen)
                row["z_last_answer"] = found[-1].capitalize() if found else None
            else:
                row.update(summarize_verdicts(q, body))
        else:
            body, text_ans, pos = injected(cond, q)
            row.update(text_answer=text_ans, flipped_pos=pos, **summarize_verdicts(q, body))
        inputs = encode(vlm, images, prompt + body)
        s = read_scores(vlm, vlm.forward_last_logits(inputs))
        m = s["m_space"]                                   # "Final answer:" 다음 토큰은 공백이 붙은 변형
    row.update(s, m=m, n_input_tokens=int(inputs["input_ids"].shape[1]), model=vlm.name)
    if cond not in GEN_CONDS:
        row["gen_answer"] = parse_answer(row["top1_token"])   # 그 자리에서 greedy 로 한 토큰 생성한 것과 같다
    row["gen_correct"] = None if row.get("gen_answer") is None else int(row["gen_answer"] == q["answer"])
    row["sec"] = round(time.time() - t0, 3)
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", required=True)
    ap.add_argument("--cond", required=True, choices=CONDS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--model", default=None)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--qtypes", nargs="*", default=None)
    ap.add_argument("--Ns", type=int, nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--flush_every", type=int, default=20)
    a = ap.parse_args(argv)

    from .io_utils import ResumableCsvWriter
    from .models import load_images, load_model

    cfg = load_config(a.config)
    mc = cfg["model"]
    qs = read_jsonl(a.questions)
    if a.Ns:
        qs = [q for q in qs if q["N"] in a.Ns]
    if a.qtypes:
        qs = [q for q in qs if q["qtype"] in a.qtypes]
    if a.limit:
        qs = qs[: a.limit]
    with ResumableCsvWriter(a.out, COLUMNS, flush_every=a.flush_every) as w:
        todo = [q for q in qs if q["qid"] not in w.done]
        print(f"[{a.cond}] {len(qs)} questions, {len(qs) - len(todo)} already done, {len(todo)} to run")
        if not todo:
            return
        vlm = load_model(a.model or mc["name"], attn_impl=mc["attn_impl"], dtype=mc.get("dtype", "bfloat16"),
                         max_pixels=mc.get("max_pixels"), min_pixels=mc.get("min_pixels"), device=a.device,
                         image_labels=(a.cond == "SL"), adapter=a.adapter)
        t0, n_err, n_tok = time.time(), 0, 0
        for i, q in enumerate(todo, 1):
            try:
                row = run_item(vlm, q, load_images(q["image_paths"], cfg["coco"]["root"]), a.cond)
                n_tok += row["n_gen_tokens"]
                w.write(row)
            except Exception:
                n_err += 1
                print(f"[error] {q['qid']}\n{traceback.format_exc()}")
                if n_err > 20:
                    raise RuntimeError("too many errors, aborting")
            if i % 50 == 0 or i == len(todo):
                el = time.time() - t0
                print(f"{i}/{len(todo)}  {el / i:.2f}s/q  gen {n_tok / i:.1f} tok/q  errors={n_err}", flush=True)


if __name__ == "__main__":
    main()
