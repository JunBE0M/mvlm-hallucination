"""POPE (HF lmms-lab/POPE, config default) → 사진 파일과 run_eval 용 문항 jsonl (docs/general_ability.md 3절).

    python scripts/make_pope.py --parquet_dir /workspace/bench_dl/pope/data
출력
  bench/pope/val2014/COCO_val2014_<id>.jpg  (parquet 의 bytes 그대로, gitignore)
  data/pope/pope.jsonl                      (N=1, qtype=pope_<분할>, in_train_any = seed 1–3 train 사진과 겹침)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re

SUFFIX = " Please answer with Yes or No."
SPLITS_DIR = "data/splits"


def train_image_ids(seeds=(1, 2, 3)) -> set[int]:
    ids: set[int] = set()
    for s in seeds:
        with open(f"{SPLITS_DIR}/coco2017_seed{s}/train.jsonl") as f:
            for line in f:
                ids.update(json.loads(line)["image_ids"])
    return ids


def obj_of(question: str) -> str:
    """'Is there a snowboard in the image?' -> 'snowboard'. POPE 원문의 오타('in the imange?')도 받는다 (문장은 원문 그대로 쓴다)."""
    m = re.fullmatch(r"Is there an? (.+) in the ima\w*\?", question.strip())
    if not m:
        raise ValueError(f"unexpected POPE question: {question!r}")
    return m.group(1)


def to_row(r: dict, train_ids: set[int]) -> dict:
    iid = int(r["image_source"].split("_")[-1])
    ans = {"yes": "Yes", "no": "No"}[r["answer"].strip().lower()]
    return dict(qid=f"pope-{r['category']}-{int(r['question_id']):04d}", pair_id=None, cls=obj_of(r["question"]), N=1,
                qtype=f"pope_{r['category']}", question=r["question"].strip() + SUFFIX, answer=ans,
                image_ids=[iid], image_paths=[f"bench/pope/val2014/{r['image_source']}.jpg"],
                present_positions=[0] if ans == "Yes" else [], absent_positions=[] if ans == "Yes" else [0],
                area_ratios=None, category=r["category"], in_train_any=iid in train_ids, source="lmms-lab/POPE")


def main(argv=None):
    import pyarrow.parquet as pq
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parquet_dir", required=True)
    ap.add_argument("--out", default="data/pope/pope.jsonl")
    ap.add_argument("--img_dir", default="bench/pope/val2014")
    args = ap.parse_args(argv)
    os.makedirs(args.img_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    train_ids = train_image_ids()
    rows = []
    for p in sorted(glob.glob(f"{args.parquet_dir}/test-*.parquet")):
        for r in pq.read_table(p).to_pylist():
            path = f"{args.img_dir}/{r['image_source']}.jpg"
            if not os.path.exists(path):
                with open(path + ".part", "wb") as g:
                    g.write(r["image"]["bytes"])
                os.replace(path + ".part", path)
            rows.append(to_row(r, train_ids))
    rows.sort(key=lambda x: x["qid"])
    with open(args.out, "w") as f:
        for x in rows:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    n_ov = sum(x["in_train_any"] for x in rows)
    print(f"{len(rows)} questions, {len({x['image_ids'][0] for x in rows})} images, in_train_any {n_ov} -> {args.out}")


if __name__ == "__main__":
    main()
