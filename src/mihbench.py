"""MIHBench Existence (github.com/pgtrece/DAB, Questions/Existence/new_{adv,pop,ran}) -> 우리 문항 jsonl.

    python -m src.mihbench --raw data/mihbench/raw --ann /workspace/coco2014/annotations/instances_val2014.json \
        --out_dir data/mihbench

원본 문항: {"question_id", "label": yes|no, "text": "Is there a {obj} in all 3 images?", "num_images": 3, "image_list": [...]}
변환:
  - question = text + " Please answer with Yes or No."  (깨진 86문항은 고친 문장, PAT 주석 참고)  (공식 스크립트 --yes_or_no 1 과 같은 문장)
  - qtype: label yes -> forall_yes, no -> forall_no. answer: Yes / No.
  - present/absent_positions: COCO val2014 instances annotation 으로 이미지별 대상 클래스 존재 여부 계산.
    (MIHBench no 문항에서 없는 이미지가 몇 장인지 확인용. 라벨과 annotation 이 어긋나면 n_label_mismatch 로 보고)
  - image_paths: "val2014/<파일명>" (configs coco.root 기준. 레포 루트에 val2014 심볼릭 링크 필요)
  - pair_id: MIHBench 는 yes/no 짝이 없으므로 qid 그대로 (Δ 짝 분석 불가, AUC/정확도만 의미 있음)
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re

SPLITS = {"adversarial": "coco_pope_adversarial_3.jsonl",
          "popular": "coco_pope_popular_3.jsonl",
          "random": "coco_pope_random_3.jsonl"}
PAT = re.compile(r"^Is there (an?) (.+?)(?: in the imange\?)? in all (\d+) images\?$")
# 원본 버그: "an X" 문항 86개가 "Is there an X in the imange? in all 3 images?" 로 깨져 있다 (adv 42 / pop 20 / ran 24).
# 문장은 "Is there an X in all 3 images?" 로 고치고 text_fixed=True, orig_text 로 표시한다.


def load_presence(ann_file):
    d = json.load(open(ann_file))
    cat = {c["id"]: c["name"] for c in d["categories"]}
    fname = {im["id"]: im["file_name"] for im in d["images"]}
    pres = collections.defaultdict(set)
    for a in d["annotations"]:
        pres[fname[a["image_id"]]].add(cat[a["category_id"]])
    return set(cat.values()), pres, set(fname.values())


def convert(raw_dir, ann_file, out_dir):
    names, pres, all_files = load_presence(ann_file)
    os.makedirs(out_dir, exist_ok=True)
    report = {}
    for split, fn in SPLITS.items():
        rows, stats = [], collections.Counter()
        for line in open(os.path.join(raw_dir, fn)):
            r = json.loads(line)
            m = PAT.match(r["text"].strip())
            assert m, r["text"]
            art, obj, N = m.group(1), m.group(2), int(m.group(3))
            text = f"Is there {art} {obj} in all {N} images?"
            fixed = text != r["text"].strip()
            stats["text_fixed"] += fixed
            assert obj in names, obj
            assert N == r["num_images"] == len(r["image_list"])
            for f in r["image_list"]:
                assert f in all_files, f
            present = [i for i, f in enumerate(r["image_list"]) if obj in pres[f]]
            absent = [i for i in range(N) if i not in present]
            ans = "Yes" if r["label"] == "yes" else "No"
            if (ans == "Yes") != (len(absent) == 0):
                stats["label_mismatch"] += 1
            if ans == "No":
                stats[f"no_n_absent={len(absent)}"] += 1
            qtype = "forall_yes" if ans == "Yes" else "forall_no"
            qid = f"mih-{split}-{r['question_id']:04d}"
            rows.append(dict(qid=qid, pair_id=qid, cls=obj, N=N, qtype=qtype,
                             question=text + " Please answer with Yes or No.", answer=ans,
                             image_ids=r["image_list"], image_paths=[f"val2014/{f}" for f in r["image_list"]],
                             present_positions=present, absent_positions=absent, area_ratios=None,
                             seed="mihbench", dataset="mihbench", split=split,
                             mih_question_id=r["question_id"], text_fixed=fixed, orig_text=r["text"]))
        with open(os.path.join(out_dir, f"{split}.jsonl"), "w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        report[split] = dict(n=len(rows), **dict(sorted(stats.items())))
        print(split, report[split])
    return report


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/mihbench/raw")
    ap.add_argument("--ann", required=True)
    ap.add_argument("--out_dir", default="data/mihbench")
    a = ap.parse_args(argv)
    convert(a.raw, a.ann, a.out_dir)


if __name__ == "__main__":
    main()
