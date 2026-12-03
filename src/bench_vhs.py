"""Visual Haystacks 여러 장 문항(multi-needle)을 우리 문항 형식으로 바꾸고 결과를 집계한다 (docs/external_benchmarks.md). CPU 전용.

Visual Haystacks (Wu et al., ICLR 2025, huggingface.co/datasets/tsunghanwu/visual_haystacks). 사진은 COCO 2017.
  ALL "For all images with a teddy bear, do all of them contain a cell phone?" / ANY "... do any of them contain ...?"
  pos_image = 기준 물체가 있는 사진(2–3장), neg_image = 기준 물체가 없는 방해 사진. 정답 yes / no.

    python -m src.bench_vhs fetch      # 문항 json (N=5·10·20) -> bench/vhs/
    python -m src.bench_vhs convert    # -> data/vhs/quant.jsonl, data/vhs/m1_aux.jsonl, data/vhs/manifest.json
    python -m src.bench_vhs images     # 서버에서 받을 COCO 사진 경로 (bash logs/fetch_coco_images.sh vhs)
    python -m src.bench_vhs check
    python -m src.bench_vhs report --tag qwen7b

문항 고르기 (2026-12-01 고정)
  N = 5, 10, 20 의 multi_needle 문항 전부에서, 7B seed 1 학생의 학습 문항 사진(data/splits/coco2017_seed1/train.jsonl)이나
  val 문항 사진(val.jsonl)이 한 장이라도 들어간 문항을 뺀다. seed 1·2·3 기준으로도 깨끗한지 clean_s123 열에 남긴다.
질문: 원문 + " Please answer with Yes or No." (우리 분할과 같은 접미사).
사진 순서: 기준 사진과 방해 사진을 문항 id 로 정한 난수로 섞는다 (needle_positions 에 기록).
qtype: ALL -> forall_yes / forall_no, ANY -> exists_yes / exists_no.
사진별 분해 (m1-규칙): 사진마다 기준 물체 a_i 와 대상 물체 t_i 를 기존 단일 사진 질문으로 묻고
  ALL = min_i max(-a_i, t_i), ANY = max_i min(a_i, t_i). 보조 문항 파일 m1_aux.jsonl 을 src.per_image 로 판독한다.
재추출 묶음: (기준 물체, 대상 물체) 쌍.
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

import numpy as np
import pandas as pd

from . import bench_common as BC
from .data import read_jsonl, write_jsonl

REPO = "tsunghanwu/visual_haystacks"
NS = (5, 10, 20)
SRC = "bench/vhs"
OUT_DIR = "data/vhs"
QFILE, AUX = "quant.jsonl", "m1_aux.jsonl"
RAW, ANA = "results/vhs/raw", "results/vhs/analysis"
SPLIT_ROOT = "data/splits"
SUFFIX = " Please answer with Yes or No."
KST = timezone(timedelta(hours=9))
FILE_RE = re.compile(r"^(train2017|val2017)/(\d{12})\.jpg$")


def src_file(n: int, src: str = SRC) -> Path:
    return Path(src) / "multi_needle" / f"visual_haystack_{n}.json"


def fetch(src: str = SRC):
    from huggingface_hub import hf_hub_download
    for n in NS:
        hf_hub_download(REPO, f"multi_needle/visual_haystack_{n}.json", repo_type="dataset", local_dir=src)
        print(src_file(n, src), len(json.load(open(src_file(n, src)))))


def obj_name(s: str) -> str:
    return re.sub(r"^(a|an)\s+", "", s.strip(), flags=re.I)


def split_ids(seeds=(1,), kinds=("train", "val"), root: str = SPLIT_ROOT) -> set[int]:
    out = set()
    for s in seeds:
        for k in kinds:
            p = Path(root) / f"coco2017_seed{s}" / f"{k}.jsonl"
            if p.exists():
                out |= {i for q in read_jsonl(p) for i in q["image_ids"]}
    return out


def coco_presence(ann_dir: str = "annotations") -> dict[int, set]:
    pres: dict[int, set] = {}
    for sp in ("val2017", "train2017"):
        A = json.load(open(Path(ann_dir) / f"instances_{sp}.json"))
        cats = {c["id"]: c["name"] for c in A["categories"]}
        for im in A["images"]:
            pres.setdefault(im["id"], set())
        for a in A["annotations"]:
            pres[a["image_id"]].add(cats[a["category_id"]])
    return pres


def parse_item(q: dict) -> tuple[str, str, str, str, str]:
    """(질문 원문, 정답 Yes/No, family, 기준 물체, 대상 물체)."""
    text = q["conversations"][0]["value"].strip()
    ans = q["conversations"][1]["value"].strip().lower()
    if ans not in ("yes", "no"):
        raise ValueError(f"정답 형식: {ans!r}")
    if "do all of them" in text:
        fam = "forall"
    elif "do any of them" in text:
        fam = "exists"
    else:
        raise ValueError(f"ALL/ANY 형식이 아님: {text!r}")
    return text, "Yes" if ans == "yes" else "No", fam, obj_name(q["needle"]), obj_name(q["target"])


def build_records(data: dict[int, list], excl1: set, excl123: set, pres: dict) -> tuple[list[dict], dict]:
    """data: {N: 원본 문항 목록}. 반환: (깨끗한 문항, 개수 기록)."""
    recs, counts = [], {}
    for n, items in data.items():
        c = dict(total=len(items), kept=0)
        for i, q in enumerate(items):
            text, ans, fam, anc, tgt = parse_item(q)
            paths = list(q["pos_image"]) + list(q["neg_image"])
            for p in paths:
                if not FILE_RE.match(p):
                    raise ValueError(f"사진 경로 형식: {p!r}")
            if len(paths) != n:
                raise ValueError(f"N={n} 인데 사진 {len(paths)}장")
            ids = [int(FILE_RE.match(p).group(2)) for p in paths]
            if set(ids) & excl1:
                continue
            qid = f"vhs-n{n:02d}-{i:04d}"
            order = list(range(n))
            random.Random(qid).shuffle(order)
            ids_o, paths_o = [ids[k] for k in order], [paths[k] for k in order]
            n_pos = len(q["pos_image"])
            recs.append(dict(
                qid=qid, pair_id=qid, cls=tgt, N=n, qtype=f"{fam}_{ans.lower()}", answer=ans,
                question=text + SUFFIX, image_ids=ids_o, image_paths=paths_o,
                present_positions=[k for k, j in enumerate(ids_o) if tgt in pres.get(j, set())],
                absent_positions=[k for k, j in enumerate(ids_o) if tgt not in pres.get(j, set())],
                bench="visual_haystacks", family=fam, anchor=anc, target=tgt, question_orig=text,
                needle_positions=sorted(order.index(k) for k in range(n_pos)),
                anchor_positions=[k for k, j in enumerate(ids_o) if anc in pres.get(j, set())],
                cluster=f"{anc}|{tgt}", clean_s123=not (set(ids) & excl123), src_index=i))
            c["kept"] += 1
        counts[n] = c
    return recs, counts


def aux_records(recs: list[dict]) -> list[dict]:
    """사진별 분해용 보조 문항: 문항마다 기준 물체·대상 물체 두 개 (src.per_image 가 (물체, 사진) 단위로 판독)."""
    out = []
    for r in recs:
        for role, obj in (("a", r["anchor"]), ("t", r["target"])):
            out.append(dict(qid=f"{r['qid']}|{role}", pair_id=r["qid"], cls=obj, N=r["N"], qtype="aux", answer="",
                            image_ids=r["image_ids"], image_paths=r["image_paths"],
                            present_positions=r["anchor_positions"] if role == "a" else r["present_positions"]))
    return out


def m1_scores(single: pd.DataFrame, Q: pd.DataFrame) -> pd.Series:
    """단일 사진 판독(key = 물체|사진) -> 문항별 분해 점수. ALL = min max(-a, t), ANY = max min(a, t)."""
    s = single.drop_duplicates("key").set_index("key")["m"].astype(float)
    out = {}
    for qid, r in Q.iterrows():
        a = np.array([s.get(f"{r.anchor.replace(' ', '_')}|{i}", np.nan) for i in r.image_ids])
        t = np.array([s.get(f"{r.target.replace(' ', '_')}|{i}", np.nan) for i in r.image_ids])
        if np.isnan(a).any() or np.isnan(t).any():
            continue
        out[qid] = float(np.min(np.maximum(-a, t))) if r.family == "forall" else float(np.max(np.minimum(a, t)))
    return pd.Series(out, name="m1-규칙")


def _sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def convert(src: str = SRC, out_dir: str = OUT_DIR, ann_dir: str = "annotations") -> dict:
    data = {n: json.load(open(src_file(n, src))) for n in NS}
    excl1 = split_ids((1,))
    excl123 = split_ids((1, 2, 3))
    recs, counts = build_records(data, excl1, excl123, coco_presence(ann_dir))
    os.makedirs(out_dir, exist_ok=True)
    qp, ap = Path(out_dir) / QFILE, Path(out_dir) / AUX
    write_jsonl(recs, qp)
    write_jsonl(aux_records(recs), ap)
    D = pd.DataFrame(recs)
    man = dict(
        dataset="visual_haystacks_multi_needle", doc="docs/external_benchmarks.md", created_by="python -m src.bench_vhs convert",
        created_kst=datetime.now(KST).strftime("%Y-%m-%d %H:%M"), source=f"huggingface.co/datasets/{REPO}",
        files={n: dict(path=str(src_file(n, src)), sha256=_sha(src_file(n, src))) for n in NS},
        rule="7B seed 1 학습·val 문항 사진이 한 장이라도 들어간 문항 제외 (seed 1·2·3 기준은 clean_s123 열)",
        suffix=SUFFIX, counts={str(k): v for k, v in counts.items()},
        table={f"N{n}": {f"{fam}_{a}": int(((D.N == n) & (D.family == fam) & (D.answer == a)).sum())
                         for fam in ("forall", "exists") for a in ("Yes", "No")} for n in NS},
        clean_s123=int(D.clean_s123.sum()), n_images=int(len({i for l in D.image_ids for i in l})),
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
    for q in read_jsonl(qp):
        if set(q["image_ids"]) & excl1:
            errs.append(f"{q['qid']}: seed 1 학습·val 사진 포함")
            break
    return errs


def report(tag: str, raw: str = RAW, out_dir: str = ANA, nb: int = 2000, seed: int = 0) -> str:
    Q = pd.DataFrame(read_jsonl(Path(OUT_DIR) / QFILE)).set_index("qid")
    extra = {}
    sp = Path(raw) / f"vhs_m1_single_{tag}.csv"
    if sp.exists():
        extra["m1-규칙"] = m1_scores(pd.read_csv(sp), Q)
    M = BC.find_methods(raw, tag, "vhs", extra)
    if not M:
        raise FileNotFoundError(f"{raw} 에 {tag} 결과가 없음")
    subsets = {}
    for fam in ("forall", "exists"):
        for n in NS:
            subsets[f"{fam}_N{n}"] = Q[(Q.family == fam) & (Q.N == n)]
        subsets[f"{fam}_all"] = Q[Q.family == fam]
    T = BC.run_subsets(subsets, M, nb, seed)
    return BC.save(T, out_dir, tag, f"Visual Haystacks 여러 장, {tag}", list(M))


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
        print(json.dumps({k: man[k] for k in ("counts", "table", "clean_s123", "n_images", "questions")}, ensure_ascii=False, indent=1))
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
