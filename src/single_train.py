"""단일 사진 학생의 학습 재료 (docs/single_image_control.md): 다중 사진 train 문항을 사진 한 장짜리 존재 질문으로 푼다.

    python -m src.single_train --train_q data/splits/coco2017_seed1/train.jsonl \
        --single results/coco2017_custom/raw/m1/coco2017_s1_m1_single_train_qwen7b.csv --kind exp --seed 1 \
        --out_q data/splits/coco2017_seed1/train_single_exp.jsonl \
        --out_teacher results/coco2017_custom/raw/teacher/coco2017_s1_teacher_single_exp_qwen7b.csv

kind
  exp : 노출 일치. 문항의 모든 사진 자리마다 한 문항 (seed 1: 16,000). b 가 그 사진을 본 횟수만큼 다시 나온다.
  cnt : 문항 수 일치. 문항마다 사진 한 자리를 무작위로 뽑는다 (seed 1: 3,200). RNG = Random(f"single|{seed}|{qid}")
출력
  out_q       : N=1 문항 jsonl. question = per_image.SINGLE_TEMPLATE, answer = 그 사진에 객체가 있으면 Yes, qtype = single_yes | single_no
  out_teacher : distill.teacher_table 이 읽는 형식 (qid, qtype, N, answer, m_list, m_full). m 은 --single (바닐라의 단일 사진 점수).
                loss ce 에서는 학습 문항 목록과 묶음 순서를 정하는 데만 쓰인다.
학습 (src.distill 의 학습 루프는 그대로):
    python -m src.distill train --teacher <out_teacher> --train_q <out_q> --loss ce --group 40 ...   # exp: 400 step
    python -m src.distill train --teacher <out_teacher> --train_q <out_q> --loss ce --group 8 ...    # cnt: 400 step
  qtype 이 single_* 라 distill.family 가 exists 로 분류하고, N=1 이라 묶음 종류가 (exists, 1) 하나뿐이다.
"""
from __future__ import annotations

import argparse
import json
import random

from .data import read_jsonl, write_jsonl
from .per_image import SINGLE_TEMPLATE

KINDS = ("exp", "cnt")
TEACHER_COLS = ["qid", "qtype", "N", "answer", "m_list", "m_full", "key"]


def image_key(cls: str, image_id) -> str:
    """per_image.run_single 과 같은 키."""
    return f"{cls.replace(' ', '_')}|{image_id}"


def single_items(qs: list[dict], kind: str, seed: int) -> list[dict]:
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r} (choices: {KINDS})")
    out = []
    for q in qs:
        slots = range(q["N"]) if kind == "exp" else [random.Random(f"single|{seed}|{q['qid']}").randrange(q["N"])]
        for pos in slots:
            present = pos in q["present_positions"]
            out.append({
                "qid": f"{q['qid']}__img{pos}", "pair_id": q["qid"], "src_qid": q["qid"], "src_qtype": q["qtype"],
                "src_N": q["N"], "src_pos": pos, "cls": q["cls"], "N": 1,
                "qtype": "single_yes" if present else "single_no",
                "question": SINGLE_TEMPLATE.format(obj=q["cls"]), "answer": "Yes" if present else "No",
                "image_ids": [q["image_ids"][pos]], "image_paths": [q["image_paths"][pos]],
                "present_positions": [0] if present else [], "absent_positions": [] if present else [0],
                "key": image_key(q["cls"], q["image_ids"][pos]),
                "seed": q.get("seed"), "dataset": q.get("dataset"), "split": f"{q.get('split', 'train')}_single_{kind}",
            })
    return out


def teacher_rows(items: list[dict], single_m: dict[str, float]) -> list[dict]:
    miss = [it["key"] for it in items if it["key"] not in single_m]
    if miss:   # 건너뛰면 학습 문항 수와 묶음이 달라진다
        raise ValueError(f"단일 사진 점수가 없는 항목 {len(miss)}개 (예: {miss[:3]})")
    return [{"qid": it["qid"], "qtype": it["qtype"], "N": 1, "answer": it["answer"],
             "m_list": json.dumps([single_m[it["key"]]]), "m_full": single_m[it["key"]], "key": it["key"]} for it in items]


def main(argv=None):
    import pandas as pd
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train_q", required=True, help="다중 사진 train 문항 jsonl")
    ap.add_argument("--single", required=True, help="같은 문항의 M1 단일 사진 csv (src.per_image, 바닐라)")
    ap.add_argument("--kind", choices=KINDS, required=True)
    ap.add_argument("--seed", type=int, required=True, help="cnt 의 자리 추첨에 쓰는 seed (데이터 seed 와 같게)")
    ap.add_argument("--out_q", required=True)
    ap.add_argument("--out_teacher", required=True)
    args = ap.parse_args(argv)
    items = single_items(read_jsonl(args.train_q), args.kind, args.seed)
    S = pd.read_csv(args.single).drop_duplicates("key")
    rows = teacher_rows(items, dict(zip(S.key, S.m.astype(float))))
    write_jsonl(items, args.out_q)
    pd.DataFrame(rows, columns=TEACHER_COLS).to_csv(args.out_teacher, index=False)
    n_yes = sum(it["answer"] == "Yes" for it in items)
    print(f"kind {args.kind}: {len(items)} single-image questions (Yes {n_yes} / No {len(items) - n_yes}), "
          f"{len({it['key'] for it in items})} unique (cls, image) pairs -> {args.out_q}, {args.out_teacher}")


if __name__ == "__main__":
    main()
