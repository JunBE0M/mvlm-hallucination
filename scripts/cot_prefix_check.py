"""정답 판정 주입(O)·반사실 주입(F)의 입력 글과 답 토큰 확인 (docs/final_verification.md 2.2). CPU, 가중치 없이 처리기만 쓴다.

    python scripts/cot_prefix_check.py [--out results/cot/analysis/prefix_check.txt]

확인하는 것 (모델마다)
  1. 대화 형식: src.models 의 chat_text 와 같은 방식으로 만든 글의 끝 (assistant 자리).
  2. 써 넣은 글: "글 + 판정 줄 + Final answer:" 가, 같은 판정 줄을 assistant 메시지로 넣고 대화 형식을 적용한 글에서
     끝의 종료 토큰만 뺀 것과 글자 그대로 같은가 (특수 토큰이 빠지거나 더 들어가지 않았는가).
  3. 토큰: 끝의 세 토큰이 "Final", " answer", ":" 인가. 그 뒤에 " Yes" / " No" 를 붙이면 토큰이 정확히 하나 늘고,
     그 번호가 점수에 쓴 번호 (공백 붙은 변형) 와 같은가. 첫 답 토큰 자리 (D·R) 에서는 공백 없는 변형이 한 토큰인가.
  4. 생성 설정 (generation_config.json): 생성 조건의 실제 디코딩에 걸리는 기본값 (반복 벌점 등).
로컬 캐시에 처리기가 없는 모델은 건너뛴다.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import cot_eval as C  # noqa: E402

MODELS = {"Qwen2.5-VL-7B": "Qwen/Qwen2.5-VL-7B-Instruct", "Qwen2.5-VL-3B": "Qwen/Qwen2.5-VL-3B-Instruct", "InternVL3-8B": "OpenGVLab/InternVL3-8B-hf"}


def chat(proc, n: int, text: str, assistant: str | None = None) -> str:
    msgs = [{"role": "user", "content": [{"type": "image"} for _ in range(n)] + [{"type": "text", "text": text}]}]
    if assistant is not None:
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": assistant}]})
    return proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=assistant is None)


def check(name: str, repo: str, say) -> None:
    from transformers import AutoProcessor
    try:
        proc = AutoProcessor.from_pretrained(repo, local_files_only=True)
    except Exception as e:
        say(f"\n######## {name}: 처리기가 로컬에 없어 건너뜀 ({type(e).__name__})")
        return
    tok = proc.tokenizer
    say(f"\n######## {name} ({repo})")
    for fam, qtype, pres in (("forall", "forall_no", [0, 1, 3]), ("exists", "exists_yes", [2])):
        n = 4
        q = dict(qid="x", cls="dog", N=n, qtype=qtype, present_positions=pres, absent_positions=[k for k in range(n) if k not in pres],
                 question=("Is there a dog in all 4 images?" if fam == "forall" else "Is there a dog in any of the 4 images?") + C.SUFFIX)
        for cond in ("O", "F"):
            prompt = chat(proc, n, C.user_text(cond, q))
            body, text_ans, pos = C.injected(cond, q)
            full = prompt + body
            ref = chat(proc, n, C.user_text(cond, q), assistant=body)
            tail = ref[len(full):] if ref.startswith(full) else None
            ids = tok(full, add_special_tokens=False).input_ids
            last3 = [tok.decode([i]) for i in ids[-3:]]
            ok_tok = True
            detail = []
            for w in (" Yes", " No"):
                one = tok(w, add_special_tokens=False).input_ids
                more = tok(full + w, add_special_tokens=False).input_ids
                good = len(one) == 1 and more[:-1] == ids and more[-1] == one[0]
                ok_tok &= good
                detail.append(f"{w!r} -> {one}{'' if good else ' (불일치)'}")
            say(f"- {cond} · {fam} ({qtype}): 대화 형식을 적용한 글과 같은가 {'예' if tail is not None else '아니오'}"
                f" (뺀 끝 부분 {tail!r}) | 끝의 세 토큰 {last3} | 다음 토큰 {', '.join(detail)} -> {'맞음' if ok_tok and tail is not None else '확인 필요'}")
            if cond == "O" and fam == "forall":
                say(f"  assistant 자리 직전의 글: {prompt[-60:]!r}")
                say(f"  써 넣은 글: {body!r}")
                sp = tok.all_special_tokens
                say("  특수 토큰 수: " + ", ".join(f"{s} {full.count(s)}" for s in sp if full.count(s)))
    d = chat(proc, 2, "Is there a dog in all 2 images?" + C.SUFFIX)
    ids = tok(d, add_special_tokens=False).input_ids
    first = {w: tok(w, add_special_tokens=False).input_ids for w in ("Yes", "No")}
    ok = all(len(v) == 1 and tok(d + w, add_special_tokens=False).input_ids == ids + v for w, v in first.items())
    say(f"- D·R 의 첫 답 토큰: 'Yes' -> {first['Yes']}, 'No' -> {first['No']}, 글 끝에 붙이면 한 토큰만 늘어남: {'예' if ok else '아니오'}")
    hits = glob.glob(os.path.expanduser(f"~/.cache/huggingface/hub/models--{repo.replace('/', '--')}/snapshots/*/generation_config.json"))
    if hits:
        g = json.load(open(hits[0]))
        say(f"- 생성 설정 (generation_config.json): { {k: v for k, v in g.items() if k not in ('transformers_version',)} }")
        say("  src.cot_eval.generate 는 do_sample=False, temperature·top_p·top_k=None 만 덮어쓴다. 나머지 기본값 (repetition_penalty 등) 은 그대로 걸린다.")
    else:
        say("- 생성 설정 파일이 로컬 캐시에 없다 (모델 저장소에 없으면 transformers 기본값: 반복 벌점 없음).")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/cot/analysis/prefix_check.txt")
    a = ap.parse_args(argv)
    L = []

    def say(*x):
        s = " ".join(str(v) for v in x)
        print(s)
        L.append(s)

    say("정답 판정 주입(O)·반사실 주입(F)의 입력 글과 답 토큰 확인. 가중치 없이 처리기만 쓴 확인이다 (logit 값 자체는 GPU 에서만 다시 잴 수 있다).")
    for name, repo in MODELS.items():
        check(name, repo, say)
    Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
