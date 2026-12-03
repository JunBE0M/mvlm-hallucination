"""M1 기준선: 이미지마다 따로 "Is there a {obj} in the image?" 를 묻고 m_i 를 얻은 뒤 규칙으로 집계.

    python -m src.per_image --model qwen2.5-vl-3b --out results/raw/m1_single_qwen3b.csv

1) questions.jsonl 에 등장하는 고유 (cls, image_id) 쌍마다 단일 이미지 m_i = logit(Yes) - logit(No) 를 계산 (재시작 가능).
2) 집계는 analyze 단계에서: forall -> min_i m_i, exists -> max_i m_i (그 외 mean 도 비교용으로 저장).
   python -m src.per_image --aggregate --single results/raw/m1_single_qwen3b.csv --out results/raw/m1_agg_qwen3b.csv

문항에 `single_prompt`(사진 한 장에 줄 질문 전체)와 `single_prompt_id` 가 있으면 SINGLE_TEMPLATE 대신 그 질문을 쓰고,
판독 키를 (single_prompt_id, image_id) 로 만든다 (NLVR2 처럼 문장마다 사진별 질문이 다른 경우, src/bench_nlvr2.py).
`present_positions` 가 None 이면 present 열은 -1 (사진별 정답 없음). 두 필드가 없는 기존 문항 파일은 동작이 같다.
"""
from __future__ import annotations

import argparse
import json
import time
import traceback

import numpy as np

from .data import load_config, read_jsonl

SINGLE_TEMPLATE = "Is there a {obj} in the image? Please answer with Yes or No."
SINGLE_COLS = ["key", "cls", "image_id", "image_path", "present", "logit_yes", "logit_no", "m", "model"]
AGG_COLS = ["qid", "pair_id", "cls", "N", "qtype", "answer", "m_min", "m_max", "m_mean", "m", "pred", "correct",
            "rule", "model"]


def item_key(q: dict, iid) -> str:
    """사진 한 장 판독의 키. 기본은 (클래스, 사진). 문항에 single_prompt 가 있으면 (문장 id, 사진)."""
    if q.get("single_prompt"):
        return f"{q['single_prompt_id']}|{iid}"
    return f"{q['cls'].replace(' ', '_')}|{iid}"


def item_prompt(q: dict) -> str:
    """사진 한 장에 줄 질문. 기본은 SINGLE_TEMPLATE, 문항에 single_prompt 가 있으면 그것."""
    return q.get("single_prompt") or SINGLE_TEMPLATE.format(obj=q["cls"])


def collect_items(qs: list[dict]) -> tuple[dict, dict]:
    """고유 판독 항목 {key: 행} 과 {key: 질문}."""
    items, prompts = {}, {}
    for q in qs:
        pres = q.get("present_positions")
        for iid, p, pos in zip(q["image_ids"], q["image_paths"], range(q["N"])):
            key = item_key(q, iid)
            items.setdefault(key, dict(key=key, cls=q["cls"], image_id=iid, image_path=p,
                                       present=int(pos in pres) if pres is not None else -1))
            prompts.setdefault(key, item_prompt(q))
    return items, prompts


def run_single(args):
    from .io_utils import ResumableCsvWriter
    from .models import load_images, load_model
    cfg = load_config(args.config)
    mc = cfg["model"]
    qs = read_jsonl(args.questions)
    items, prompts = collect_items(qs)
    with ResumableCsvWriter(args.out, SINGLE_COLS, key="key", flush_every=50) as w:
        todo = [it for k, it in items.items() if k not in w.done]
        if args.shard:
            i, k = map(int, args.shard.split("/"))
            import zlib
            todo = [it for it in todo if zlib.crc32(it["key"].encode()) % k == i]
        print(f"{len(items)} unique (cls, image) pairs, {len(todo)} to run", flush=True)
        if not todo:
            return
        vlm = load_model(args.model or mc["name"], attn_impl="sdpa", dtype=mc.get("dtype", "bfloat16"),
                         max_pixels=mc.get("max_pixels"), min_pixels=mc.get("min_pixels"), device=args.device,
                         adapter=args.adapter)
        at = vlm.answer_tokens
        t0 = time.time()
        for i, it in enumerate(todo, 1):
            try:
                imgs = load_images([it["image_path"]], cfg["coco"]["root"])
                inputs = vlm.build_inputs(imgs, prompts[it["key"]])
                lg = vlm.forward_last_logits(inputs)
                ly, ln = float(lg[at.yes]), float(lg[at.no])
                w.write({**it, "logit_yes": ly, "logit_no": ln, "m": ly - ln, "model": vlm.name})
            except Exception:
                print(f"[error] {it['key']}\n{traceback.format_exc()}")
            if i % 500 == 0 or i == len(todo):
                print(f"{i}/{len(todo)}  {(time.time() - t0) / i:.3f}s/img", flush=True)


def aggregate(args):
    import pandas as pd
    s = pd.read_csv(args.single).set_index("key")
    qs = read_jsonl(args.questions)
    rows = []
    for q in qs:
        keys = [item_key(q, iid) for iid in q["image_ids"]]
        ms = s.loc[keys, "m"].to_numpy()
        m_min, m_max, m_mean = float(ms.min()), float(ms.max()), float(ms.mean())
        rule = "min" if q["qtype"].startswith("forall") else "max"
        m = m_min if rule == "min" else m_max
        pred = "Yes" if m > 0 else "No"
        rows.append(dict(qid=q["qid"], pair_id=q["pair_id"], cls=q["cls"], N=q["N"], qtype=q["qtype"],
                         answer=q["answer"], m_min=m_min, m_max=m_max, m_mean=m_mean, m=m, pred=pred,
                         correct=int(pred == q["answer"]), rule=rule, model=s["model"].iloc[0]))
    pd.DataFrame(rows, columns=AGG_COLS).to_csv(args.out, index=False)
    print(f"wrote {len(rows)} rows to {args.out}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", default="data/questions.jsonl")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--adapter", default=None, help="peft LoRA 디렉터리 (실험 B student)")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--shard", default=None, help="i/k: crc32(key) %% k == i 인 항목만 (여러 GPU 분할, 출력 파일은 따로)")
    ap.add_argument("--single", default=None, help="--aggregate 시 단일 이미지 결과 csv")
    args = ap.parse_args(argv)
    aggregate(args) if args.aggregate else run_single(args)


if __name__ == "__main__":
    main()
