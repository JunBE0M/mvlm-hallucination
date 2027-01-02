"""일반 단계별 추론(Z)을 생성 상한만 바꿔 다시 돌린다 (docs/final_verification.md 3절, 실험 B).

    python -m src.track src.cot_long --model qwen2.5-vl-7b --questions data/splits/coco2017_seed1/test.jsonl \
        --qtypes forall_yes forall_no --max_new_tokens 512 --out results/cot_long/raw/cotlong_s1_test_Z512_qwen7b.csv

src.cot_eval 은 바꾸지 않고 그 함수를 그대로 쓴다: 프롬프트 (user_text 의 "Z"), 생성 호출 (탐욕적, 모델 기본 생성 설정),
"Final answer:" 찾기 (split_final), 점수를 읽는 자리 (모델이 쓴 "Final answer:" 다음 토큰, 없으면 붙여서).
달라지는 것은 생성 상한과 저장하는 원자료뿐이다.
Idefics3·Gemma 4 (src.models_ext.ExtVLM) 는 입력만 그 모델의 build_inputs 와 같은 호출로 만든다 (encode, docs/ext_cot_oi_vhs.md 6절).

저장 (문항마다)
  gen_text, gen_token_ids (json), n_gen_tokens, finish_reason (eos = 종료 토큰으로 끝남 / length = 상한에 닿음)
  natural_final (모델이 "Final answer:" 를 썼는가), gen_answer (그 뒤에 쓴 Yes/No), forced (평가 코드가 "Final answer:" 를 붙였는가), parse_ok
  case: 자연 완료 (natural_final 이고 답 있음) / 답 없음 (natural_final 인데 답 없음) / 붙여 읽음 (forced)
  logit_yes_space, logit_no_space, logit_yes_nospace, logit_no_nospace, m (= 공백 붙은 변형의 차이, 기존 Z 와 같은 정의), top1_token
  repetition_penalty (실제로 걸린 모델 기본값), max_new_tokens
  sec_gen (생성: 프롬프트 처리 1회 + 토큰마다 한 걸음씩의 자기회귀 디코딩), sec_read (쓴 글을 다시 넣어 점수를 읽는 forward 1회)
"""
from __future__ import annotations

import argparse
import json
import time
import traceback

from . import cot_eval as C
from .data import load_config, read_jsonl

COLUMNS = C.META + ["cond", "max_new_tokens", "case", "natural_final", "forced", "parse_ok", "gen_answer", "gen_correct", "finish_reason",
                    "n_gen_tokens", "gen_text", "gen_token_ids", "m", "m_space", "m_nospace", "logit_yes_space", "logit_no_space",
                    "logit_yes_nospace", "logit_no_nospace", "top1_token", "repetition_penalty", "n_prompt_tokens", "n_input_tokens", "sec_gen", "sec_read", "sec", "model"]


def eos_ids(vlm) -> set[int]:
    e = getattr(vlm.model.generation_config, "eos_token_id", None)
    if e is None:
        e = vlm.processor.tokenizer.eos_token_id
    return set(e) if isinstance(e, (list, tuple)) else {e}


def encode(vlm, images, text: str):
    """chat template 을 적용한 글과 사진을 모델 입력으로. 기존 모델은 src.cot_eval.encode 그대로다.
    Idefics3·Gemma 4 는 직접 답 평가 (ExtVLM.build_inputs) 와 같이 사진 목록을 한 겹 더 감싸서 넘긴다."""
    if getattr(vlm, "takes_family", False):
        return vlm.processor(text=[text], images=[list(images)], return_tensors="pt", **vlm._call_kw).to(vlm.model.device)
    return C.encode(vlm, images, text)


def generate_ids(vlm, inputs, max_new_tokens: int) -> tuple[str, list[int], str]:
    """src.cot_eval.generate 와 같은 호출. 생성한 글, 토큰 번호, 종료 사유를 돌려준다."""
    out = vlm.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None, top_k=None)
    new = out[0, inputs["input_ids"].shape[1]:].tolist()
    reason = "eos" if new and new[-1] in eos_ids(vlm) else ("length" if len(new) >= max_new_tokens else "other")
    return vlm.processor.tokenizer.decode(new, skip_special_tokens=True), new, reason


def run_item(vlm, q: dict, images, max_new_tokens: int) -> dict:
    t0 = time.time()
    row = {c: q.get(c) for c in C.META}
    prompt = vlm.chat_text(q["N"], C.user_text("Z", q))
    inputs = encode(vlm, images, prompt)
    gen, ids, reason = generate_ids(vlm, inputs, max_new_tokens)
    t1 = time.time()
    body, ans, fail = C.split_final(gen)
    forced_inputs = encode(vlm, images, prompt + body)
    logits = vlm.forward_last_logits(forced_inputs)
    at = vlm.answer_tokens
    ly_s, ln_s = float(logits[at.variants[" Yes"]]), float(logits[at.variants[" No"]])
    ly_n, ln_n = float(logits[at.yes]), float(logits[at.no])
    case = "붙여 읽음" if fail else ("자연 완료" if ans is not None else "답 없음")
    row.update(cond="Z", max_new_tokens=max_new_tokens, case=case, natural_final=int(not fail), forced=int(fail), parse_ok=int(ans is not None),
               gen_answer=ans, gen_correct=None if ans is None else int(ans == q["answer"]), finish_reason=reason, n_gen_tokens=len(ids),
               gen_text=gen, gen_token_ids=json.dumps(ids), m=ly_s - ln_s, m_space=ly_s - ln_s, m_nospace=ly_n - ln_n,
               logit_yes_space=ly_s, logit_no_space=ln_s, logit_yes_nospace=ly_n, logit_no_nospace=ln_n,
               top1_token=vlm.processor.tokenizer.decode([int(logits.argmax())]),
               repetition_penalty=getattr(vlm.model.generation_config, "repetition_penalty", None),
               n_prompt_tokens=int(inputs["input_ids"].shape[1]), n_input_tokens=int(forced_inputs["input_ids"].shape[1]),
               sec_gen=round(t1 - t0, 3), sec_read=round(time.time() - t1, 3), sec=round(time.time() - t0, 3), model=vlm.name)
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_new_tokens", type=int, required=True)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--model", default=None)
    ap.add_argument("--qtypes", nargs="*", default=["forall_yes", "forall_no"])
    ap.add_argument("--Ns", type=int, nargs="*", default=None)
    ap.add_argument("--pairs_per_N", type=int, default=None, help="N 마다 처음 k 개 최소 쌍만 (개발 표본용)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--flush_every", type=int, default=10)
    a = ap.parse_args(argv)

    from .io_utils import ResumableCsvWriter
    from .models import load_images, load_model

    cfg = load_config(a.config)
    mc = cfg["model"]
    qs = [q for q in read_jsonl(a.questions) if q["qtype"] in a.qtypes and (not a.Ns or q["N"] in a.Ns)]
    if a.pairs_per_N:
        keep = set()
        for n in sorted({q["N"] for q in qs}):
            keep |= set(sorted({q["pair_id"] for q in qs if q["N"] == n})[: a.pairs_per_N])
        qs = [q for q in qs if q["pair_id"] in keep]
    with ResumableCsvWriter(a.out, COLUMNS, flush_every=a.flush_every) as w:
        todo = [q for q in qs if q["qid"] not in w.done]
        print(f"[Z, max_new_tokens={a.max_new_tokens}] {len(qs)} questions, {len(qs) - len(todo)} already done, {len(todo)} to run")
        if not todo:
            return
        vlm = load_model(a.model or mc["name"], attn_impl=mc["attn_impl"], dtype=mc.get("dtype", "bfloat16"),
                         max_pixels=mc.get("max_pixels"), min_pixels=mc.get("min_pixels"), device=a.device)
        print(f"generation_config: {vlm.model.generation_config.to_dict()}", flush=True)
        t0, n_err, n_tok, n_nat = time.time(), 0, 0, 0
        for i, q in enumerate(todo, 1):
            try:
                row = run_item(vlm, q, load_images(q["image_paths"], cfg["coco"]["root"]), a.max_new_tokens)
                n_tok += row["n_gen_tokens"]
                n_nat += row["case"] == "자연 완료"
                w.write(row)
            except Exception:
                n_err += 1
                print(f"[error] {q['qid']}\n{traceback.format_exc()}")
                if n_err > 20:
                    raise RuntimeError("too many errors, aborting")
            if i % 20 == 0 or i == len(todo):
                el = time.time() - t0
                print(f"{i}/{len(todo)}  {el / i:.2f}s/q  gen {n_tok / i:.1f} tok/q  자연 완료 {n_nat}/{i}  errors={n_err}", flush=True)


if __name__ == "__main__":
    main()
