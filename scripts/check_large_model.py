"""큰 모델(docs/large_model.md 2·3절) 실행 전 점검. GPU 필요.

single: 단일 사진 질문 20개 (val seed 1 의 고유 (클래스, 사진), test 는 쓰지 않음)
  - 최상위 토큰이 Yes/No 인지, Yes/No 토큰 id 가 3B·7B 와 같은지 (9454 / 2753)
  - fp32 경로(forward_last_logits)와 모델 기본 forward 의 최상위 토큰 일치, logit 최대 차이
  - 단일 사진 정확도 (임계값 0)
split: 같은 모델을 GPU 1장(--device cuda)과 여러 장(--device auto)으로 올려 test 문항 24개의 m 차이를 잰다.
  CUDA_VISIBLE_DEVICES 에 2장 이상을 보이게 하고 실행한다. 기준: 최대 |Δm| < 1e-3 (large_model.md 3절).

  python scripts/check_large_model.py single --model qwen2.5-vl-32b --device auto --out results/large_model/check_single.json
  python scripts/check_large_model.py split  --model qwen2.5-vl-7b --out results/large_model/check_split_7b.json
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data import load_config, read_jsonl  # noqa: E402
from src.per_image import collect_items  # noqa: E402

QWEN_YES_NO = (9454, 2753)


def _load(name, device, cfg):
    from src.models import load_model
    mc = cfg["model"]
    return load_model(name, attn_impl="sdpa", dtype=mc.get("dtype", "bfloat16"), max_pixels=mc.get("max_pixels"),
                      min_pixels=mc.get("min_pixels"), device=device)


def single(args, cfg):
    import torch
    from src.models import load_images
    qs = read_jsonl("data/splits/coco2017_seed1/val.jsonl")
    items, prompts = collect_items(qs)
    picked = list(items.values())[: args.n]
    vlm = _load(args.model, args.device, cfg)
    at = vlm.answer_tokens
    tok = vlm.processor.tokenizer
    rows = []
    for it in picked:
        inputs = vlm.build_inputs(load_images([it["image_path"]], cfg["coco"]["root"]), prompts[it["key"]])
        with torch.inference_mode():
            ref = vlm.model(**inputs, use_cache=False).logits[0, -1].float().cpu()
        mine = vlm.forward_last_logits(inputs).float().cpu()
        m = float(mine[at.yes] - mine[at.no])
        rows.append(dict(key=it["key"], present=it["present"], m=m, pred_yes=m > 0,
                         top1=tok.decode([int(mine.argmax())]), top1_same=int(ref.argmax()) == int(mine.argmax()),
                         max_abs_diff=float((ref - mine).abs().max())))
    n = len(rows)
    out = dict(model=args.model, device=args.device, hf_id=vlm.hf_id, yes_no_ids=[at.yes, at.no],
               yes_no_ids_same_as_qwen25=(at.yes, at.no) == QWEN_YES_NO,
               top1_is_yes_no=sum(r["top1"] in ("Yes", "No") for r in rows) / n,
               top1_same=sum(r["top1_same"] for r in rows) / n,
               max_abs_diff=max(r["max_abs_diff"] for r in rows),
               single_acc=sum(r["pred_yes"] == bool(r["present"]) for r in rows) / n,
               vram_gb={str(i): round(torch.cuda.max_memory_reserved(i) / 2**30, 2) for i in range(torch.cuda.device_count())},
               rows=rows)
    out["ok"] = out["yes_no_ids_same_as_qwen25"] and out["top1_is_yes_no"] == 1.0 and out["top1_same"] == 1.0
    return out


def split(args, cfg):
    import torch
    from src.models import load_images
    if torch.cuda.device_count() < 2:
        raise SystemExit("split 점검은 GPU 2장 이상이 보여야 한다")
    qs = read_jsonl("data/splits/coco2017_seed1/test.jsonl")[: args.n]
    res = {}
    for device in ("cuda", "auto"):
        vlm = _load(args.model, device, cfg)
        at = vlm.answer_tokens
        ms = []
        for q in qs:
            inputs = vlm.build_inputs(load_images(q["image_paths"], cfg["coco"]["root"]), q["question"])
            lg = vlm.forward_last_logits(inputs)
            ms.append(float(lg[at.yes] - lg[at.no]))
        devs = sorted({str(p.device) for p in vlm.model.parameters()})
        res[device] = dict(m=ms, devices=devs)
        del vlm
        gc.collect()
        torch.cuda.empty_cache()
    diffs = [abs(a - b) for a, b in zip(res["cuda"]["m"], res["auto"]["m"])]
    out = dict(model=args.model, n=len(qs), qids=[q["qid"] for q in qs], max_abs_dm=max(diffs),
               devices_auto=res["auto"]["devices"], m_cuda=res["cuda"]["m"], m_auto=res["auto"]["m"])
    out["ok"] = out["max_abs_dm"] < 1e-3 and len(out["devices_auto"]) >= 2
    return out


def main(argv=None):

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["single", "split"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--n", type=int, default=None, help="문항 수 (single 20, split 24)")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    args.n = args.n or (20 if args.mode == "single" else 24)
    cfg = load_config(args.config)
    out = single(args, cfg) if args.mode == "single" else split(args, cfg)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in out.items() if k not in ("rows", "m_cuda", "m_auto", "qids")}, ensure_ascii=False))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
