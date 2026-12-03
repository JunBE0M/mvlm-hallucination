"""모델 점검 (다중 사진 결과를 보기 전, 단일 사진 질문만으로). docs/nonqwen_models.md 8절. 서버의 레포 루트에서:

    python scripts/pilot_ext.py --model idefics3-8b --out results/session1204/pilot_idefics3.json [--n 20]

하는 일
  1. self_check: fp32 로 다시 계산한 마지막 위치 logit 이 모델의 기본 forward 와 같은 최상위 토큰을 내는지 (새 모델 클래스만).
  2. seed 1 test 의 단일 사진 질문 n 개 (있음 n/2, 없음 n/2, 키 순서로 고정): 최상위 토큰, m, 사진 토큰 수, 걸린 시간.
  3. 판정: 최상위 토큰의 90% 이상이 그 모델에 정해 둔 답 토큰 변형(Yes/No)이어야 한다. 아니면 종료 코드 1 로 끝낸다
     (그 모델의 다중 사진 실행을 시작하지 않는다).
단일 사진 인식(AUC·적중)도 함께 적는다. 다중 사진 문항은 넣지 않는다.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_config, read_jsonl  # noqa: E402
from src.per_image import collect_items  # noqa: E402


def pick_items(qs: list[dict], n: int) -> tuple[list[dict], dict]:
    items, prompts = collect_items(qs)
    rows = sorted(items.values(), key=lambda r: r["key"])
    pres, absn = [r for r in rows if r["present"] == 1][: n // 2], [r for r in rows if r["present"] == 0][: n - n // 2]
    return pres + absn, prompts


def run_pilot(vlm, items: list[dict], prompts: dict, load) -> dict:
    """load(image_path) -> PIL 사진. 모델·사진 읽기와 분리해 CPU 에서 테스트한다."""
    at, tok = vlm.answer_tokens, vlm.processor.tokenizer
    names = {i: s for s, i in at.variants.items()}
    names.update({at.yes: "primary_yes", at.no: "primary_no"})
    rows, t0, first = [], time.time(), None
    for it in items:
        inputs = vlm.build_inputs([load(it["image_path"])], prompts[it["key"]])
        first = first if first is not None else inputs
        lg = vlm.forward_last_logits(inputs)
        top1 = int(lg.argmax())
        rows.append(dict(key=it["key"], present=it["present"], m=float(lg[at.yes] - lg[at.no]), top1_id=top1,
                         top1_token=tok.decode([top1]), top1_is_primary=top1 in (at.yes, at.no),
                         top1_variant=names.get(top1, "other"), n_image_tokens=vlm.segments(inputs).n_tokens().tolist(),
                         n_input_tokens=int(inputs["input_ids"].shape[1])))
    sec = (time.time() - t0) / max(len(rows), 1)
    share = sum(r["top1_is_primary"] for r in rows) / len(rows)
    pres, absn = [r["m"] for r in rows if r["present"] == 1], [r["m"] for r in rows if r["present"] == 0]
    out = dict(model=vlm.name, n=len(rows), answer_tokens=dict(yes=at.yes, no=at.no, yes_text=tok.decode([at.yes]), no_text=tok.decode([at.no])),
               top1_primary_share=share, top1_tokens=dict(Counter(r["top1_token"] for r in rows).most_common(8)),
               single_acc=sum((r["m"] > 0) == bool(r["present"]) for r in rows) / len(rows),
               m_present=sum(pres) / max(len(pres), 1), m_absent=sum(absn) / max(len(absn), 1),
               sec_per_image=round(sec, 3), rows=rows)
    if hasattr(vlm, "self_check"):
        out["self_check"] = vlm.self_check(first)
    out["ok"] = share >= 0.9 and out.get("self_check", {"ok": True})["ok"]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--questions", default="data/splits/coco2017_seed1/test.jsonl")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    from src.models import load_images, load_model
    cfg = load_config(a.config)
    mc = cfg["model"]
    items, prompts = pick_items(read_jsonl(a.questions), a.n)
    vlm = load_model(a.model, attn_impl=mc["attn_impl"], dtype=mc.get("dtype", "bfloat16"), max_pixels=mc.get("max_pixels"),
                     min_pixels=mc.get("min_pixels"), device=a.device)
    res = run_pilot(vlm, items, prompts, lambda p: load_images([p], cfg["coco"]["root"])[0])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(f"[pilot {a.model}] 최상위 토큰이 정해 둔 답 토큰인 비율 {res['top1_primary_share']:.2f} {res['top1_tokens']} | "
          f"단일 사진 정확도 {res['single_acc']:.2f} (m 있음 {res['m_present']:+.2f}, 없음 {res['m_absent']:+.2f}) | "
          f"사진 토큰 {res['rows'][0]['n_image_tokens']} | {res['sec_per_image']}초/장 | self_check {res.get('self_check')}")
    print("PILOT_OK" if res["ok"] else "PILOT_FAIL")
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
