"""LIVE 본 실험(사진 4장) 문항을 우리 문항 형식으로 바꾸고 결과를 집계한다 (docs/external_benchmarks.md). CPU 전용.

LIVE (arXiv 2611.35892, huggingface.co/datasets/Tong613/LIVE-multi-image-bench, MIT 표기). 사진은 COCO val2014 파일 이름이고,
같은 id 의 COCO 2017 파일(train2017 또는 val2017)로 바꿔 쓴다. 항목마다 Yes 질문과 No 질문이 한 쌍이다.
  예: "Is there a lid in image 1?", "Is the motorcycle black in any of image 1 and image 4?", "... in each of image 2 and image 3?"

    python -m src.bench_live fetch      # main/main_k4_questions_*.json -> bench/live/
    python -m src.bench_live convert    # -> data/live/quant.jsonl, data/live/m1_aux.jsonl, data/live/manifest.json
    python -m src.bench_live images     # 서버에서 받을 COCO 사진 경로 (bash logs/fetch_coco_images.sh live)
    python -m src.bench_live check
    python -m src.bench_live report --tag qwen7b

문항 고르기 (2026-12-01 고정)
  1. 묶음의 사진 4장 중 하나라도 7B seed 1 학생의 학습·val 문항 사진이면 그 묶음의 항목을 뺀다.
  2. 질문에 부정어("no", "not", "none")가 있는 항목은 뺀다 (사진별 분해의 min / max 가 정의되지 않음).
  3. ∀(each) 항목은 모두 쓴다. ∀ 항목마다 같은 묶음·같은 과제의 ∃(any) 항목 하나와 한 장 항목 하나를 고른다
     (∃ 는 지정 사진 수가 같은 것을 먼저, 없으면 같은 묶음·과제의 아무 것). 한 번 고른 항목은 다시 고르지 않는다.
     난수 seed 는 "live-match".
질문: 원문 + " Please answer with Yes or No.". 사진 4장 앞에 "Image k: " 번호를 넣어 돌린다 (run_eval --image_labels).
qtype: each -> forall, any -> exists, 한 장 -> single (yes/no).
사진별 분해 (m1): 지정 사진마다 원문의 "in each/any of image ... / in image k" 를 "in the image" 로 바꾼 질문으로 묻고
  ∀ min, ∃·한 장 max (보조 문항 파일, src.per_image 의 single_prompt 경로와 --aggregate).
재추출 묶음: 사진 4장 묶음(scenario).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from . import bench_common as BC
from .data import read_jsonl, write_jsonl

REPO = "Tong613/LIVE-multi-image-bench"
TASKS = ("objects", "attributes", "relationships")
SRC = "bench/live"
OUT_DIR = "data/live"
QFILE, AUX = "quant.jsonl", "m1_aux.jsonl"
RAW, ANA = "results/live/raw", "results/live/analysis"
SPLIT_ROOT = "data/splits"
SUFFIX = " Please answer with Yes or No."
SINGLE_SUFFIX = " Please answer with Yes or No."
KST = timezone(timedelta(hours=9))
NAME_RE = re.compile(r"COCO_val2014_(\d{12})\.jpg$")
TARGET_RE = re.compile(r"\s+in\s+(?:(?:each|any)\s+of\s+)?image\s+\d+(?:(?:\s*,\s*|\s+and\s+)image\s+\d+)*", re.I)
NEG_RE = re.compile(r"\b(no|not|none|nothing|nobody)\b", re.I)


def src_file(task: str, src: str = SRC) -> Path:
    return Path(src) / "main" / f"main_k4_questions_{task}.json"


def fetch(src: str = SRC):
    from huggingface_hub import hf_hub_download
    for t in TASKS:
        hf_hub_download(REPO, f"main/main_k4_questions_{t}.json", repo_type="dataset", local_dir=src)
        print(src_file(t, src), len(json.load(open(src_file(t, src)))))


def family(q: str) -> str:
    t = q.lower()
    return "forall" if "each of image" in t else ("exists" if "any of image" in t else "single")


def targets(qtype: str) -> list[int]:
    """qtype "14" -> [0, 3] (지정 사진, 0부터)."""
    return [int(c) - 1 for c in str(qtype)]


def mentioned(q: str) -> list[int]:
    return sorted({int(x) - 1 for x in re.findall(r"image\s+(\d+)", q, re.I)})


def single_question(q: str) -> tuple[str, bool]:
    """지정 사진 표현을 "in the image" 로 바꾼 질문과 성공 여부."""
    s, n = TARGET_RE.subn(" in the image", q.strip(), count=1)
    return s, n == 1 and not re.search(r"image\s+\d", s, re.I)


def split_ids(seeds=(1,), kinds=("train", "val"), root: str = SPLIT_ROOT) -> set[int]:
    out = set()
    for s in seeds:
        for k in kinds:
            p = Path(root) / f"coco2017_seed{s}" / f"{k}.jsonl"
            if p.exists():
                out |= {i for q in read_jsonl(p) for i in q["image_ids"]}
    return out


def coco_where(ann_dir: str = "annotations") -> dict[int, str]:
    where = {}
    for sp in ("val2017", "train2017"):
        for im in json.load(open(Path(ann_dir) / f"instances_{sp}.json"))["images"]:
            where[im["id"]] = sp
    return where


def items(data: dict[str, list], excl: set) -> tuple[list[dict], dict]:
    """원본 항목 -> 거를 정보가 붙은 항목 목록 (묶음 겹침·부정어·형식 확인)."""
    out, drop = [], {"학습·val 사진 겹침": 0, "부정어": 0, "형식": 0}
    for task, rows in data.items():
        for i, r in enumerate(rows):
            ids = [int(NAME_RE.search(x).group(1)) for x in r["image_id"]]
            if set(ids) & excl:
                drop["학습·val 사진 겹침"] += 1
                continue
            yq, nq = r["yes_question"].strip(), r["no_question"].strip()
            if NEG_RE.search(yq) or NEG_RE.search(nq):
                drop["부정어"] += 1
                continue
            tg = targets(r["qtype"])
            fy, fn = family(yq), family(nq)
            sy, oky = single_question(yq)
            sn, okn = single_question(nq)
            if not (fy == fn and mentioned(yq) == tg == mentioned(nq) and oky and okn
                    and (fy != "single" or len(tg) == 1) and (fy == "single" or len(tg) >= 2)):
                drop["형식"] += 1
                continue
            out.append(dict(task=task, idx=i, family=fy, targets=tg, ids=ids, yes_q=yq, no_q=nq, yes_s=sy, no_s=sn,
                            scenario="-".join(map(str, sorted(ids))), type=r.get("type", "")))
    return out, drop


def match(rows: list[dict], seed: str = "live-match") -> list[dict]:
    """∀ 항목 전부 + ∀ 항목마다 같은 묶음·과제의 ∃ 하나와 한 장 하나."""
    rng = random.Random(seed)
    by = {}
    for r in rows:
        by.setdefault((r["scenario"], r["task"], r["family"]), []).append(r)
    for v in by.values():
        rng.shuffle(v)
    used, out = set(), []
    for r in [r for r in rows if r["family"] == "forall"]:
        out.append({**r, "match": "∀"})
        for fam in ("exists", "single"):
            cand = [c for c in by.get((r["scenario"], r["task"], fam), []) if (c["task"], c["idx"]) not in used]
            if fam == "exists":
                same = [c for c in cand if len(c["targets"]) == len(r["targets"])]
                cand = same or cand
            if cand:
                c = cand[0]
                used.add((c["task"], c["idx"]))
                out.append({**c, "match": "같은 지정 사진 수" if len(c["targets"]) == len(r["targets"]) else "같은 묶음"})
    return out


def build_records(sel: list[dict], where: dict) -> tuple[list[dict], list[dict]]:
    recs, aux = [], []
    for r in sel:
        paths = [f"{where[i]}/{i:012d}.jpg" for i in r["ids"]]
        for ans, q, s in (("Yes", r["yes_q"], r["yes_s"]), ("No", r["no_q"], r["no_s"])):
            qid = f"live-{r['task'][:3]}-{r['idx']:05d}-{ans[0].lower()}"
            rec = dict(qid=qid, pair_id=f"live-{r['task'][:3]}-{r['idx']:05d}", cls=r["task"], N=4,
                       qtype=f"{r['family']}_{ans.lower()}", answer=ans, question=q + SUFFIX,
                       image_ids=r["ids"], image_paths=paths, present_positions=None, absent_positions=None,
                       bench="live", family=r["family"], task=r["task"], targets=r["targets"], n_targets=len(r["targets"]),
                       question_orig=q, single_text=s, cluster=r["scenario"], match=r["match"], scenario_type=r["type"])
            recs.append(rec)
            sp = s + SINGLE_SUFFIX
            aux.append(dict(qid=qid, pair_id=rec["pair_id"], cls=r["task"], N=len(r["targets"]), qtype=rec["qtype"],
                            answer=ans, image_ids=[r["ids"][k] for k in r["targets"]],
                            image_paths=[paths[k] for k in r["targets"]], present_positions=None,
                            single_prompt=sp, single_prompt_id="q" + hashlib.sha1(sp.encode()).hexdigest()[:12]))
    return recs, aux


def _sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def convert(src: str = SRC, out_dir: str = OUT_DIR, ann_dir: str = "annotations") -> dict:
    data = {t: json.load(open(src_file(t, src))) for t in TASKS}
    rows, drop = items(data, split_ids((1,)))
    sel = match(rows)
    recs, aux = build_records(sel, coco_where(ann_dir))
    os.makedirs(out_dir, exist_ok=True)
    qp, ap = Path(out_dir) / QFILE, Path(out_dir) / AUX
    write_jsonl(recs, qp)
    write_jsonl(aux, ap)
    D = pd.DataFrame(recs)
    excl123 = split_ids((1, 2, 3))
    man = dict(
        dataset="live_main_k4", doc="docs/external_benchmarks.md", created_by="python -m src.bench_live convert",
        created_kst=datetime.now(KST).strftime("%Y-%m-%d %H:%M"), source=f"huggingface.co/datasets/{REPO}",
        files={t: dict(path=str(src_file(t, src)), sha256=_sha(src_file(t, src)), n=len(data[t])) for t in TASKS},
        dropped_items=drop, usable_items={f: sum(r["family"] == f for r in rows) for f in ("forall", "exists", "single")},
        selected_items={f: int((D[D.answer == "Yes"].family == f).sum()) for f in ("forall", "exists", "single")},
        questions_by_family_task={f"{f}/{t}": int(((D.family == f) & (D.task == t)).sum())
                                  for f in ("forall", "exists", "single") for t in TASKS},
        match=D[D.answer == "Yes"].match.value_counts().to_dict(), scenarios=int(D.cluster.nunique()),
        n_images=int(len({i for l in D.image_ids for i in l})),
        clean_s123_scenarios=int(sum(not (set(map(int, s.split("-"))) & excl123) for s in D.cluster.unique())),
        questions=dict(path=str(qp), sha256=_sha(qp), n=len(recs)), aux=dict(path=str(ap), sha256=_sha(ap)))
    with open(Path(out_dir) / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(man, f, ensure_ascii=False, indent=1)
    return man


def check(out_dir: str = OUT_DIR) -> list[str]:
    errs = []
    qp = Path(out_dir) / QFILE
    man = json.load(open(Path(out_dir) / "manifest.json"))
    if _sha(qp) != man["questions"]["sha256"]:
        errs.append("문항 파일 sha256 이 manifest 와 다름")
    excl1 = split_ids((1,))
    Q = read_jsonl(qp)
    if any(set(q["image_ids"]) & excl1 for q in Q):
        errs.append("seed 1 학습·val 사진이 들어간 문항이 있음")
    if any(NEG_RE.search(q["question_orig"]) for q in Q):
        errs.append("부정어 문항이 있음")
    return errs


def report(tag: str, raw: str = RAW, out_dir: str = ANA, nb: int = 2000, seed: int = 0) -> str:
    Q = pd.DataFrame(read_jsonl(Path(OUT_DIR) / QFILE)).set_index("qid")
    M = BC.find_methods(raw, tag, "live")
    if not M:
        raise FileNotFoundError(f"{raw} 에 {tag} 결과가 없음")
    subsets = {f: Q[Q.family == f] for f in ("forall", "exists", "single")}
    subsets["forall_objects"] = Q[(Q.family == "forall") & (Q.task == "objects")]
    subsets["exists_objects"] = Q[(Q.family == "exists") & (Q.task == "objects")]
    T = BC.run_subsets(subsets, M, nb, seed)
    return BC.save(T, out_dir, tag, f"LIVE 본 실험 (사진 4장), {tag}", list(M))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("fetch", "convert", "images", "check"):
        sub.add_parser(c)
    r = sub.add_parser("report")
    r.add_argument("--tag", required=True)
    r.add_argument("--nb", type=int, default=2000)
    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        fetch()
    elif a.cmd == "convert":
        man = convert()
        print(json.dumps({k: man[k] for k in ("dropped_items", "usable_items", "selected_items", "questions_by_family_task",
                                               "match", "scenarios", "n_images", "clean_s123_scenarios", "questions")},
                         ensure_ascii=False, indent=1))
    elif a.cmd == "images":
        print("\n".join(sorted({p for q in read_jsonl(Path(OUT_DIR) / QFILE) for p in q["image_paths"]})))
    elif a.cmd == "check":
        errs = check()
        print("\n".join(errs) if errs else "OK")
        sys.exit(1 if errs else 0)
    elif a.cmd == "report":
        print(report(a.tag, nb=a.nb))


if __name__ == "__main__":
    main()
