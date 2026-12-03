"""MIHBench Existence 를 우리 문항 형식으로 바꾸고 결과를 집계한다 (docs/mihbench_students.md). CPU 전용.

MIHBench(github.com/pgtrece/DAB) Existence 세 분할(random / popular / adversarial, 분할마다 800문항, N=3)을
우리 분할(data/splits/*.jsonl)과 같은 필드로 바꾼다. 평가는 기존 모듈을 그대로 쓴다
(src.run_eval / per_image / dab / isolated, logs/queue_gen.sh 의 mih_* 단계).

    python -m src.bench_mih convert                 # -> data/mih/existence.jsonl, data/mih/manifest.json
    python -m src.bench_mih check                   # 부분집합 규칙 재계산, 우리 분할과의 사진 중복 0 확인
    python -m src.bench_mih images                  # 서버에서 받을 사진 경로 (train2017/..., val2017/...)
    python -m src.bench_mih report --tag qwen7b     # results/mihbench/raw -> results/mihbench/analysis

문항 변환
  - 질문: 원문 + " Please answer with Yes or No." (우리 분할과 같은 접미사). 원문의 문장 오류
    ("Is there an elephant in the imange? in all 3 images?")도 그대로 두고 text_error 로 표시한다.
  - cls: 원문의 물체 이름 (모두 COCO 2017 범주 이름과 같다). 정답: 공식 label (yes -> forall_yes / Yes).
  - 사진: COCO_val2014_<id>.jpg 를 같은 id 의 COCO 2017 파일로 (train2017/ 또는 val2017/).
  - present_positions / absent_positions / area_ratios: COCO 2017 주석 기준 (공식 라벨이 아님).

부분집합 (2026-12-01, 결과를 보기 전에 고정. docs/mihbench_students.md 3-2)
  official          공식 라벨 그대로 2,400문항. 분할 사이·안의 같은 문항도 그대로 둔다 (원 논문과 같은 셈법)
  label_consistent  공식 라벨과 COCO 주석이 같은 문항 (Yes = 모든 사진에 객체 있음, No = 한 장 이상 없음).
                    문장 오류 문항 제외. 같은 문항(문장·사진 목록·라벨이 같음)은 random -> popular -> adversarial
                    순서로 처음 나온 하나만
  single_cx         adversarial 문항 가운데 공식 라벨과 COCO 주석이 같고 문장 오류가 없으며, No 는 정확히 한 장만
                    없고 Yes 는 모든 사진에 있는 문항. adversarial 안의 같은 문항은 처음 나온 하나만
  COCO 주석도 틀릴 수 있다. label_consistent 는 라벨 잡음을 줄인 부분집합이지 정답이 보장된 부분집합이 아니다.

집계 (report)
  - 임계값 0 (m > 0 이면 Yes). 외부 데이터에서 임계값을 다시 고르지 않는다.
  - 정확도, 균형 정확도((적중 + 1 − 거짓 Yes)/2), 거짓 Yes(정답 No 를 Yes 로), 적중(정답 Yes 를 Yes 로), Yes 비율, AUC.
    label_consistent 는 Yes 가 적어서(약 36%) 정확도가 No 쪽으로 치우친 방법에 유리하다. 균형 정확도를 함께 본다.
  - 부트스트랩: 같은 문항 재추출(정답 Yes / No 를 따로), 모든 방법에 같은 재추출을 써서 짝지은 차이를 낸다.
  - 오류 분해: 바닐라 정오 × m1-min 정오. "바닐라 틀림, m1-min 맞음"(B)은 사진별로 나눠 물으면 회복되는 오류다.
    공동 입력에서의 사진 간 간섭도 들어 있으므로 순수한 집계 오류라고 단정하지 않는다.
    교정률: B·C 안에서 그 방법이 맞힌 비율. 손상률: 바닐라가 맞힌 문항 가운데 그 방법이 틀린 비율.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .data import load_coco_index, read_jsonl, write_jsonl

MIH_DIR = "bench/mihbench/DAB/Questions"
EXIST_FILES = {
    "random": "Existence/new_ran/coco_pope_random_3.jsonl",
    "popular": "Existence/new_pop/coco_pope_popular_3.jsonl",
    "adversarial": "Existence/new_adv/coco_pope_adversarial_3.jsonl",
}
ABBR = {"random": "ran", "popular": "pop", "adversarial": "adv"}
ANN_DIR = "annotations"
COCO_SPLITS = ("val2017", "train2017")
OUT_DIR = "data/mih"
QFILE = "existence.jsonl"
SPLIT_ROOT = "data/splits"
SPLIT_SEEDS = (1, 2, 3)
SUFFIX = " Please answer with Yes or No."
TEXT_RE = re.compile(r"^Is there (?:a|an) (?P<obj>.+?)(?P<err> in the imange\?)? in all (?P<n>\d+) images\?$")
FILE_RE = re.compile(r"COCO_val2014_(\d{12})\.jpg$")
SUBSETS = ("official", "label_consistent", "single_cx")
RAW = "results/mihbench/raw"
ANA = "results/mihbench/analysis"
KST = timezone(timedelta(hours=9))


# ------------------------------------------------------------------ 변환
def parse_text(text: str) -> tuple[str, bool, int]:
    """원문 -> (물체 이름, 문장 오류 여부, N). 형식 밖이면 ValueError."""
    m = TEXT_RE.match(text.strip())
    if not m:
        raise ValueError(f"MIHBench Existence 형식이 아님: {text!r}")
    return m["obj"], bool(m["err"]), int(m["n"])


def class_groups(split_root: str = SPLIT_ROOT, seed: int = 1) -> tuple[list[str], list[str]]:
    """(학습 20개 클래스, 처음 보는 5개 클래스). 우리 분할 manifest 에서 읽는다."""
    m = json.load(open(Path(split_root) / f"coco2017_seed{seed}" / "manifest.json"))
    return list(m["classes"]), list(m["unseen_class"]["chosen"])


def group_of(cls: str, train20, unseen5) -> str:
    return "train20" if cls in train20 else ("unseen5" if cls in unseen5 else "other")


def assign_subsets(recs: list[dict]) -> list[dict]:
    """기본 필드(answer, coco_n_absent, text_error, mih_split, first_all, first_split)로 부분집합 표시를 붙인다."""
    for r in recs:
        yes = r["answer"] == "Yes"
        agree = (r["coco_n_absent"] == 0) if yes else (r["coco_n_absent"] >= 1)
        r["coco_agree"] = agree
        r["label_consistent"] = bool(agree and not r["text_error"] and r["first_all"])
        r["single_cx"] = bool(r["mih_split"] == "adversarial" and agree and not r["text_error"] and r["first_split"]
                              and r["coco_n_absent"] == (0 if yes else 1))
    return recs


def convert_records(src_dir: str, indexes: dict, train20, unseen5) -> list[dict]:
    """MIHBench Existence 세 파일 -> 문항 목록 (EXIST_FILES 순서, 파일 안 순서 유지)."""
    cats = indexes[COCO_SPLITS[0]].cat_name_to_id
    for sp in COCO_SPLITS[1:]:
        if indexes[sp].cat_name_to_id != cats:
            raise ValueError("val2017 / train2017 주석의 범주가 다름")
    where: dict[int, str] = {}
    for sp in COCO_SPLITS:
        for i in indexes[sp].images:
            where.setdefault(i, sp)
    recs, seen_all = [], set()
    for split, rel in EXIST_FILES.items():
        seen_split = set()
        for r in read_jsonl(Path(src_dir) / rel):
            obj, err, n = parse_text(r["text"])
            names = list(r["image_list"])
            N = int(r["num_images"])
            if not (n == N == len(names)):
                raise ValueError(f"{split} {r['question_id']}: 문장의 N={n}, num_images={N}, 사진 {len(names)}장")
            ids = []
            for x in names:
                mm = FILE_RE.search(x)
                if not mm:
                    raise ValueError(f"{split} {r['question_id']}: 사진 이름 형식이 아님 {x!r}")
                ids.append(int(mm.group(1)))
            if obj not in cats:
                raise KeyError(f"{split} {r['question_id']}: COCO 범주에 없는 이름 {obj!r}")
            missing = [i for i in ids if i not in where]
            if missing:
                raise KeyError(f"{split} {r['question_id']}: COCO 2017 주석에 없는 사진 {missing}")
            label = str(r["label"]).strip().lower()
            if label not in ("yes", "no"):
                raise ValueError(f"{split} {r['question_id']}: label {r['label']!r}")
            srcs = [where[i] for i in ids]
            ratio = [indexes[s].area_ratio.get(cats[obj], {}).get(i) for s, i in zip(srcs, ids)]
            present = [k for k, x in enumerate(ratio) if x is not None]
            key = (r["text"], tuple(names), label)
            qid = f"mih-{ABBR[split]}-{int(r['question_id']):04d}"
            recs.append(dict(
                qid=qid, pair_id=qid, cls=obj, N=N, qtype="forall_yes" if label == "yes" else "forall_no",
                question=r["text"].strip() + SUFFIX, answer="Yes" if label == "yes" else "No",
                image_ids=ids, image_paths=[f"{s}/{indexes[s].images[i]['file_name']}" for s, i in zip(srcs, ids)],
                present_positions=present, absent_positions=[k for k in range(N) if k not in present],
                area_ratios=[round(x or 0.0, 6) for x in ratio],
                bench="mihbench_existence", mih_split=split, question_id=int(r["question_id"]), question_orig=r["text"],
                text_error=err, coco_n_absent=N - len(present), cls_group=group_of(obj, train20, unseen5),
                first_all=key not in seen_all, first_split=key not in seen_split))
            seen_all.add(key)
            seen_split.add(key)
    if len({r["qid"] for r in recs}) != len(recs):
        raise ValueError("qid 중복")
    return assign_subsets(recs)


def our_split_images(split_root: str = SPLIT_ROOT, seeds=SPLIT_SEEDS) -> dict[str, set[int]]:
    """우리 분할의 사진 id. {"all": 모든 문항 파일과 풀, "s1_train": seed 1 학습 문항(7B 학생이 본 사진)}."""
    out = {"all": set(), "s1_train": set()}
    for s in seeds:
        d = Path(split_root) / f"coco2017_seed{s}"
        for f in sorted(d.glob("*.jsonl")):
            ids = {i for q in read_jsonl(f) for i in q["image_ids"]}
            out["all"] |= ids
            if s == 1 and f.name == "train.jsonl":
                out["s1_train"] |= ids
        mf = d / "manifest.json"
        if mf.exists():
            for p in json.load(open(mf)).get("pools", {}).values():
                out["all"] |= set(p.get("image_ids", []))
    return out


def subset_counts(recs: list[dict]) -> dict:
    D = pd.DataFrame(recs)
    out = {}
    for s in SUBSETS:
        d = D if s == "official" else D[D[s]]
        out[s] = dict(n=int(len(d)), yes=int((d.answer == "Yes").sum()), no=int((d.answer == "No").sum()),
                      n_classes=int(d.cls.nunique()), n_images=int(len({i for l in d.image_ids for i in l})),
                      by_split={k: int(v) for k, v in d.mih_split.value_counts().sort_index().items()},
                      by_group={k: int(v) for k, v in d.cls_group.value_counts().sort_index().items()})
    out["coco_n_absent"] = {f"{sp}/{a}": {str(k): int(v) for k, v in g.coco_n_absent.value_counts().sort_index().items()}
                            for (sp, a), g in D.groupby(["mih_split", "answer"])}
    out["text_error"] = int(D.text_error.sum())
    out["duplicates"] = dict(not_first_all=int((~D.first_all).sum()), not_first_split=int((~D.first_split).sum()))
    return out


def overlap_report(recs: list[dict], split_root: str = SPLIT_ROOT) -> dict:
    mih = {i for r in recs for i in r["image_ids"]}
    ours = our_split_images(split_root)
    return dict(n_mih_images=len(mih), with_all_splits=len(mih & ours["all"]),
                with_seed1_train=len(mih & ours["s1_train"]), n_our_images=len(ours["all"]))


def _sha(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _git_head(path=".") -> str | None:
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return None


def convert(src_dir=MIH_DIR, ann_dir=ANN_DIR, out_dir=OUT_DIR, split_root=SPLIT_ROOT) -> dict:
    indexes = {sp: load_coco_index(Path(ann_dir) / f"instances_{sp}.json") for sp in COCO_SPLITS}
    train20, unseen5 = class_groups(split_root)
    recs = convert_records(src_dir, indexes, train20, unseen5)
    ov = overlap_report(recs, split_root)
    if ov["with_all_splits"] or ov["with_seed1_train"]:
        raise ValueError(f"우리 분할과 겹치는 사진이 있음: {ov}")
    os.makedirs(out_dir, exist_ok=True)
    qpath = Path(out_dir) / QFILE
    write_jsonl(recs, qpath)
    man = dict(
        dataset="mihbench_existence", doc="docs/mihbench_students.md", created_by="python -m src.bench_mih convert",
        created_kst=datetime.now(KST).strftime("%Y-%m-%d %H:%M"), git_head=_git_head(),
        source=dict(repo="github.com/pgtrece/DAB", commit=_git_head(Path(src_dir).parent),
                    files={sp: dict(path=rel, sha256=_sha(Path(src_dir) / rel)) for sp, rel in EXIST_FILES.items()}),
        annotations={sp: dict(path=f"{ann_dir}/instances_{sp}.json", sha256=_sha(Path(ann_dir) / f"instances_{sp}.json"))
                     for sp in COCO_SPLITS},
        question_suffix=SUFFIX, questions=dict(path=str(qpath), sha256=_sha(qpath), n=len(recs)),
        class_groups=dict(train20=train20, unseen5=unseen5),
        subset_rules={
            "official": "공식 라벨 그대로 전체 (같은 문항도 그대로)",
            "label_consistent": "공식 라벨 = COCO 2017 주석 (Yes: 모든 사진에 있음, No: 한 장 이상 없음), 문장 오류 제외, "
                                "같은 문항은 random -> popular -> adversarial 순서로 처음 나온 하나만",
            "single_cx": "adversarial, 공식 라벨 = COCO 주석, 문장 오류 제외, No 는 정확히 한 장 없음, Yes 는 모두 있음, "
                         "adversarial 안의 같은 문항은 처음 하나만",
            "threshold": "m > 0 이면 Yes. 외부 데이터에서 임계값을 고르지 않는다",
        },
        counts=subset_counts(recs), overlap=ov,
        subset_qids={s: [r["qid"] for r in recs if r[s]] for s in SUBSETS if s != "official"},
    )
    with open(Path(out_dir) / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(man, f, ensure_ascii=False, indent=1)
    return man


def check(out_dir=OUT_DIR, split_root=SPLIT_ROOT) -> list[str]:
    """저장된 문항의 부분집합 표시를 규칙으로 다시 계산해 비교하고, 사진 중복·manifest 해시를 확인한다."""
    errs = []
    qpath = Path(out_dir) / QFILE
    recs = read_jsonl(qpath)
    man = json.load(open(Path(out_dir) / "manifest.json"))
    if _sha(qpath) != man["questions"]["sha256"]:
        errs.append("문항 파일 sha256 이 manifest 와 다름")
    again = assign_subsets([dict(r) for r in recs])
    for s in ("label_consistent", "single_cx"):
        bad = [r["qid"] for r, a in zip(recs, again) if r[s] != a[s]]
        if bad:
            errs.append(f"{s}: 규칙과 다른 표시 {len(bad)}개 (예: {bad[:3]})")
        if [r["qid"] for r in recs if r[s]] != man["subset_qids"][s]:
            errs.append(f"{s}: manifest 의 문항 목록과 다름")
    for r in recs:
        if sorted(r["present_positions"] + r["absent_positions"]) != list(range(r["N"])):
            errs.append(f"{r['qid']}: 자리 표시 오류")
            break
    ov = overlap_report(recs, split_root)
    if ov["with_all_splits"] or ov["with_seed1_train"]:
        errs.append(f"우리 분할과 겹치는 사진: {ov}")
    return errs


# ------------------------------------------------------------------ 집계
STUDENT_NAMES = {
    "single_cnt": "단일 SFT (문항 수 일치)", "single_exp": "단일 SFT (노출 일치)",
    "both_m1mean": "M1-Mean 학생", "both_m2mean": "M2-Mean 학생", "both": "M2-Min 학생 (b)",
    "ce": "CE SFT", "both_gt": "GT 학생", "both_m1min": "M1-Min 학생",
}
ORDER = ["바닐라", "DAB α=0.1", "DAB α=0.5", "m1-평균", "m1-min", "m2-평균", "m2-min", *STUDENT_NAMES.values()]
METRICS = ("acc", "bacc", "fy", "hit", "yes_ratio", "auc")
REFS = ("바닐라", "M1-Min 학생")
ERR_CATS = {"A": "둘 다 맞음", "B": "바닐라 틀림, m1-min 맞음", "C": "둘 다 틀림", "D": "바닐라 맞음, m1-min 틀림"}


def auc(score, yes) -> float:
    score, yes = np.asarray(score, float), np.asarray(yes, bool)
    n1, n0 = int(yes.sum()), int((~yes).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[yes].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def metrics(m, yes) -> dict:
    m, yes = np.asarray(m, float), np.asarray(yes, bool)
    pred = m > 0
    mean = lambda x: float(x.mean()) if len(x) else float("nan")  # noqa: E731
    fy, hit = mean(pred[~yes]), mean(pred[yes])
    return dict(acc=mean(pred == yes), bacc=(hit + 1.0 - fy) / 2, fy=fy, hit=hit, yes_ratio=mean(pred),
                auc=auc(m, yes))


def _order_key(name: str):
    base = name.split(" (seed")[0]
    return (ORDER.index(base) if base in ORDER else len(ORDER), name)


def find_methods(raw: str, tag: str) -> dict[str, pd.Series]:
    """raw 폴더의 결과 파일 -> {방법 이름: qid 별 점수 m}."""
    rd = lambda p: pd.read_csv(p).drop_duplicates("qid").set_index("qid")  # noqa: E731
    M = {}
    p = Path(raw) / f"mih_e1_{tag}.csv"
    if p.exists():
        M["바닐라"] = rd(p)["m"].astype(float)
    p = Path(raw) / f"mih_m1_agg_{tag}.csv"
    if p.exists():
        A = rd(p)
        M["m1-평균"], M["m1-min"] = A["m_mean"].astype(float), A["m_min"].astype(float)
    p = Path(raw) / f"mih_m2_post_{tag}.csv"
    if p.exists():
        A = rd(p)
        M["m2-평균"], M["m2-min"] = A["m_mean"].astype(float), A["m_min"].astype(float)
    for p in sorted(glob.glob(f"{raw}/mih_dab_a*_{tag}.csv")):
        a = re.search(rf"mih_dab_a([0-9.]+)_{re.escape(tag)}\.csv$", p)
        if a:
            M[f"DAB α={a.group(1)}"] = rd(p)["m"].astype(float)
    for p in sorted(glob.glob(f"{raw}/mih_s*_B_{tag}_*.csv")):
        a = re.search(rf"mih_s(\d+)_B_{re.escape(tag)}_(.+)\.csv$", os.path.basename(p))
        if a:
            name = STUDENT_NAMES.get(a.group(2), a.group(2)) + ("" if a.group(1) == "1" else f" (seed {a.group(1)})")
            M[name] = rd(p)["m"].astype(float)
    return dict(sorted(M.items(), key=lambda kv: _order_key(kv[0])))


def strat_resamples(yes, nb: int, rng) -> list[np.ndarray]:
    yes = np.asarray(yes, bool)
    iy, i0 = np.flatnonzero(yes), np.flatnonzero(~yes)
    return [np.r_[rng.choice(iy, len(iy)), rng.choice(i0, len(i0))] for _ in range(nb)]


def error_categories(ok_v, ok_m1) -> np.ndarray:
    ok_v, ok_m1 = np.asarray(ok_v, bool), np.asarray(ok_m1, bool)
    return np.select([ok_v & ok_m1, ~ok_v & ok_m1, ~ok_v & ~ok_m1], ["A", "B", "C"], "D")


def correction_rates(ok, cat, yes) -> dict:
    ok, cat, yes = np.asarray(ok, bool), np.asarray(cat), np.asarray(yes, bool)
    f = lambda mask: float(ok[mask].mean()) if mask.any() else float("nan")  # noqa: E731
    v_ok = (cat == "A") | (cat == "D")
    return dict(fix_B=f(cat == "B"), fix_B_no=f((cat == "B") & ~yes), fix_B_yes=f((cat == "B") & yes),
                fix_C=f(cat == "C"), damage=1.0 - f(v_ok) if v_ok.any() else float("nan"))


def _ci(vals):
    v = np.asarray(vals, float)
    v = v[~np.isnan(v)]
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) else (float("nan"),) * 2


def evaluate_subset(Q: pd.DataFrame, M: dict[str, pd.Series], subset: str, nb: int, rng) -> dict[str, pd.DataFrame]:
    """한 부분집합의 지표·짝지은 차이·오류 분해·교정률. Q: 그 부분집합 문항 (qid index)."""
    yes = (Q["answer"] == "Yes").to_numpy()
    X = {}
    for k, s in M.items():
        x = s.reindex(Q.index).to_numpy(float)
        if np.isnan(x).any():
            print(f"  [경고] {subset}: {k} 결과에 없는 문항 {int(np.isnan(x).sum())}개 -> 이 부분집합에서 뺌", file=sys.stderr)
            continue
        X[k] = x
    res = strat_resamples(yes, nb, rng)
    B = {k: [metrics(x[i], yes[i]) for i in res] for k, x in X.items()}
    rows, drows = [], []
    for k, x in X.items():
        pt = metrics(x, yes)
        for mt in METRICS:
            lo, hi = _ci([b[mt] for b in B[k]])
            rows.append(dict(subset=subset, method=k, metric=mt, value=pt[mt], lo=lo, hi=hi, n=len(x),
                             n_yes=int(yes.sum()), n_no=int((~yes).sum())))
        for ref in REFS:
            if ref not in X or ref == k:
                continue
            pr = metrics(X[ref], yes)
            for mt in ("acc", "bacc", "auc", "fy"):
                lo, hi = _ci([b[mt] - r[mt] for b, r in zip(B[k], B[ref])])
                drows.append(dict(subset=subset, method=k, ref=ref, metric=mt, diff=pt[mt] - pr[mt], lo=lo, hi=hi))
    out = dict(metrics=pd.DataFrame(rows), diff=pd.DataFrame(drows))
    if "바닐라" in X and "m1-min" in X:
        ok = {k: (x > 0) == yes for k, x in X.items()}
        cat = error_categories(ok["바닐라"], ok["m1-min"])
        out["errors"] = pd.DataFrame([dict(subset=subset, cat=c, desc=ERR_CATS[c], n=int((cat == c).sum()),
                                           n_yes=int(((cat == c) & yes).sum()), n_no=int(((cat == c) & ~yes).sum()))
                                      for c in ERR_CATS])
        crow = []
        for k in X:
            if k == "바닐라":
                continue
            pt = correction_rates(ok[k], cat, yes)
            bs = [correction_rates(ok[k][i], cat[i], yes[i]) for i in res]
            for mt, v in pt.items():
                lo, hi = _ci([b[mt] for b in bs])
                crow.append(dict(subset=subset, method=k, metric=mt, value=v, lo=lo, hi=hi))
        out["correction"] = pd.DataFrame(crow)
    return out


def group_table(Q: pd.DataFrame, M: dict[str, pd.Series], col: str, subset: str) -> pd.DataFrame:
    rows = []
    for g, d in Q.groupby(col):
        yes = (d["answer"] == "Yes").to_numpy()
        for k, s in M.items():
            x = s.reindex(d.index).to_numpy(float)
            if np.isnan(x).any():
                continue
            rows.append(dict(subset=subset, by=col, group=g, method=k, n=len(d), **metrics(x, yes)))
    return pd.DataFrame(rows)


def load_questions(qpath: str) -> pd.DataFrame:
    return pd.DataFrame(read_jsonl(qpath)).set_index("qid")


def report(tag: str, raw: str = RAW, qpath: str = f"{OUT_DIR}/{QFILE}", out_dir: str = ANA, nb: int = 2000,
           seed: int = 0) -> str:
    Q = load_questions(qpath)
    M = find_methods(raw, tag)
    if not M:
        raise FileNotFoundError(f"{raw} 에 {tag} 결과가 없음")
    rng = np.random.default_rng(seed)
    parts = {k: [] for k in ("metrics", "diff", "errors", "correction")}
    for s in SUBSETS:
        d = Q if s == "official" else Q[Q[s].astype(bool)]
        o = evaluate_subset(d, M, s, nb, rng)
        for k, v in o.items():
            parts[k].append(v)
    T = {k: pd.concat(v, ignore_index=True) for k, v in parts.items() if v}
    T["groups"] = pd.concat([group_table(Q, M, "mih_split", "official"),
                             group_table(Q[Q.label_consistent.astype(bool)], M, "cls_group", "label_consistent")],
                            ignore_index=True)
    os.makedirs(out_dir, exist_ok=True)
    for k, v in T.items():
        v.to_csv(Path(out_dir) / f"{k}_{tag}.csv", index=False)
    txt = summarize(T, tag, list(M))
    Path(out_dir, f"summary_{tag}.txt").write_text(txt, encoding="utf-8")
    return txt


def summarize(T: dict, tag: str, names: list[str]) -> str:
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    L = [f"MIHBench Existence, {tag}. 임계값 0. 괄호는 95% CI (같은 문항 재추출)"]
    fmt = lambda r, p=1: f"{r.value * 100:.{p}f} [{r.lo * 100:.{p}f}, {r.hi * 100:.{p}f}]"  # noqa: E731
    fa = lambda r: f"{r.value:.3f} [{r.lo:.3f}, {r.hi:.3f}]"  # noqa: E731
    Mt = T["metrics"]
    for s in SUBSETS:
        d = Mt[Mt.subset == s]
        if d.empty:
            continue
        n = d.iloc[0]
        L.append(f"\n== {s} (문항 {n.n}: Yes {n.n_yes} / No {n.n_no})")
        rows = []
        for k in names:
            e = d[d.method == k].set_index("metric")
            if e.empty:
                continue
            rows.append({"방법": k, "정확도 %": fmt(e.loc["acc"]), "균형 정확도 %": fmt(e.loc["bacc"]),
                         "거짓 Yes %": fmt(e.loc["fy"]),
                         "적중 %": fmt(e.loc["hit"]), "Yes 비율 %": f"{e.loc['yes_ratio'].value * 100:.1f}",
                         "AUC": fa(e.loc["auc"])})
        L.append(pd.DataFrame(rows).to_string(index=False))
    if "diff" in T and not T["diff"].empty:
        L.append("\n== 짝지은 차이 (방법 − 기준)")
        D = T["diff"].copy()
        D["값"] = [f"{r.diff:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]" for r in D.itertuples()]
        L.append(D.pivot_table(index=["ref", "method"], columns=["subset", "metric"], values="값", aggfunc="first")
                 .to_string())
    if "errors" in T:
        L.append("\n== 오류 분해 (바닐라 정오 × m1-min 정오)")
        L.append(T["errors"].to_string(index=False))
        C = T["correction"].copy()
        C["값"] = [f"{r.value * 100:.1f} [{r.lo * 100:.1f}, {r.hi * 100:.1f}]" for r in C.itertuples()]
        L.append("\n== 교정률·손상률 (%). fix_B: B 안에서 맞힌 비율, fix_C: C 안에서, damage: 바닐라가 맞힌 문항 중 틀린 비율")
        for s in SUBSETS:
            c = C[C.subset == s]
            if not c.empty:
                L.append(f"-- {s}")
                L.append(c.pivot_table(index="method", columns="metric", values="값", aggfunc="first")
                         .reindex([k for k in names if k in set(c.method)])
                         [["fix_B", "fix_B_no", "fix_B_yes", "fix_C", "damage"]].to_string())
    G = T["groups"]
    if not G.empty:
        L.append("\n== 묶음별 (점추정): official 은 MIHBench 분할별, label_consistent 는 클래스 묶음별")
        G = G.assign(값=[f"{a:.3f} / {b * 100:.1f}% / {c * 100:.1f}%" for a, b, c in zip(G.auc, G.acc, G.fy)])
        L.append("값 = AUC / 정확도 / 거짓 Yes")
        L.append(G.pivot_table(index="method", columns=["subset", "group"], values="값", aggfunc="first")
                 .reindex([k for k in names if k in set(G.method)]).to_string())
        L.append("문항 수: " + ", ".join(f"{a}/{b} {n}" for (a, b), n in
                                       G.groupby(["subset", "group"]).n.first().items()))
    return "\n".join(L)


# ------------------------------------------------------------------ CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert")
    c.add_argument("--src", default=MIH_DIR)
    c.add_argument("--ann_dir", default=ANN_DIR)
    c.add_argument("--out_dir", default=OUT_DIR)
    k = sub.add_parser("check")
    k.add_argument("--out_dir", default=OUT_DIR)
    i = sub.add_parser("images")
    i.add_argument("--questions", default=f"{OUT_DIR}/{QFILE}")
    r = sub.add_parser("report")
    r.add_argument("--tag", required=True)
    r.add_argument("--raw", default=RAW)
    r.add_argument("--questions", default=f"{OUT_DIR}/{QFILE}")
    r.add_argument("--out_dir", default=ANA)
    r.add_argument("--nb", type=int, default=2000)
    a = ap.parse_args(argv)
    if a.cmd == "convert":
        man = convert(a.src, a.ann_dir, a.out_dir)
        print(json.dumps(dict(questions=man["questions"], counts=man["counts"], overlap=man["overlap"]),
                         ensure_ascii=False, indent=1))
    elif a.cmd == "check":
        errs = check(a.out_dir)
        print("\n".join(errs) if errs else "OK")
        sys.exit(1 if errs else 0)
    elif a.cmd == "images":
        print("\n".join(sorted({p for q in read_jsonl(a.questions) for p in q["image_paths"]})))
    elif a.cmd == "report":
        print(report(a.tag, a.raw, a.questions, a.out_dir, a.nb))


if __name__ == "__main__":
    main()
