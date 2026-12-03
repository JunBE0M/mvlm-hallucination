"""통제된 교체 실험 자극 생성과 점검 (docs/swap_check.md). CPU, 레포 루트에서:

    python scripts/make_swap.py build [--seed 1] [--out data/swap]
    python scripts/make_swap.py check [--seed 1] [--out data/swap]

build
  - 기반 문항: data/splits/coco2017_seed{S}/test.jsonl 의 ∀ 최소 쌍 중 N = 2·4·8 (N마다 100쌍).
  - 교체용 사진: 같은 test 에서 같은 클래스 질문에 쓰인 사진. 구간은 기준 모델(7B)의 단일 사진 점수 m1
    (results/coco2017_custom/raw/m1/coco2017_s{S}_m1_single_test_qwen7b.csv) 로 정한다. 객체 유무는 COCO 주석.
  - 조건 (기반 쌍마다, 바꾸는 자리는 원래 자리 그대로)
      C0  정답 No·Yes 문항 그대로 (기준)
      C1  No 문항, 객체 있는 사진 하나(무작위 자리) -> 강한 있음        C2  같은 자리 -> 약한 있음
      C3  No 문항, 반례 사진 -> 다른 강한 없음                          C4  반례 사진 -> 가벼운 없음
      C5  Yes 문항, 사진 하나(무작위 자리) -> 약한 있음                  C6  같은 자리 -> 강한 있음
      C7w/C7m/C7s  No 문항의 반례 자리 -> 약한 / 중간 / 강한 있음 (정답이 Yes 가 됨)
    후보가 없는 조건은 건너뛰고 manifest 에 센다. 사진은 고정 seed 난수로 고르고, 여러 문항에 다시 쓸 수 있다.
  - 출력: <out>/swap_s{S}.jsonl, <out>/manifest_s{S}.json, <out>/images_s{S}.txt (서버에서 받을 사진 목록)
check
  - sha256, 문항 형식, 정답 = COCO 주석, 바꾼 자리 외의 사진 = 기반 문항, 질문 문장 = 기반 문항, 넣은 사진의 구간,
    5개 모델의 m1 점수가 모든 (클래스, 사진)에 있는지, 조건 × N 별 Δs(7B) 분포를 출력한다.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_coco_index, read_jsonl, write_jsonl  # noqa: E402

KST = timezone(timedelta(hours=9))
NS = (2, 4, 8)
REF = "qwen7b"
MODELS = ("qwen3b", "qwen7b", "qwen3vl8b", "internvl8b", "llavaov7b")
M1 = "results/coco2017_custom/raw/m1/coco2017_s{S}_m1_single_test_{T}.csv"
# 구간: (주석상 있음 여부, 7B m1 하한, 상한). 경계는 하한 < m ≤ 상한
BINS = {
    "strong_absent": (False, -np.inf, -8.0),
    "mild_absent": (False, -6.0, -2.0),
    "weak_present": (True, 0.0, 4.0),
    "medium_present": (True, 4.0, 7.0),
    "strong_present": (True, 7.0, np.inf),
}
# 조건 -> (기반 문항, 바꿀 자리 종류, 넣을 구간)
CONDS = {
    "C1": ("no", "present", "strong_present"), "C2": ("no", "present", "weak_present"),
    "C3": ("no", "cx", "strong_absent"), "C4": ("no", "cx", "mild_absent"),
    "C5": ("yes", "any", "weak_present"), "C6": ("yes", "any", "strong_present"),
    "C7w": ("no", "cx", "weak_present"), "C7m": ("no", "cx", "medium_present"), "C7s": ("no", "cx", "strong_present"),
}


def _sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_scores(S: int, T: str) -> pd.DataFrame:
    """(cls, image_id) -> m, present, image_path."""
    d = pd.read_csv(M1.format(S=S, T=T)).drop_duplicates(["cls", "image_id"])
    return d.set_index(["cls", "image_id"])[["m", "present", "image_path"]]


class Coco:
    """val2017·train2017 주석을 합친 (클래스 이름, 사진 id) -> 최대 bbox 면적 비율."""

    def __init__(self, ann_dir: str = "annotations"):
        self.ratio: dict[str, dict[int, float]] = defaultdict(dict)
        self.images: set[int] = set()
        for sp in ("val2017", "train2017"):
            ix = load_coco_index(Path(ann_dir) / f"instances_{sp}.json")
            id2name = {v: k for k, v in ix.cat_name_to_id.items()}
            self.images |= set(ix.images)
            for cid, d in ix.area_ratio.items():
                self.ratio[id2name[cid]].update(d)

    def present(self, cls: str, img: int) -> bool:
        if img not in self.images:
            raise KeyError(f"COCO 주석에 없는 사진 {img}")
        return img in self.ratio[cls]

    def area(self, cls: str, img: int) -> float:
        return round(self.ratio[cls].get(img, 0.0), 6)


def base_pairs(S: int) -> list[tuple[dict, dict]]:
    Q = read_jsonl(f"data/splits/coco2017_seed{S}/test.jsonl")
    by = defaultdict(dict)
    for q in Q:
        if q["qtype"].startswith("forall") and q["N"] in NS:
            by[q["pair_id"]][q["qtype"]] = q
    pairs = [(d["forall_no"], d["forall_yes"]) for _, d in sorted(by.items())]
    n = Counter(no["N"] for no, _ in pairs)
    assert all(n[k] == 100 for k in NS), n
    return pairs


def pools(sc: pd.DataFrame) -> dict[str, dict[str, list[int]]]:
    out: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for (cls, img), r in sc.iterrows():
        for b, (pres, lo, hi) in BINS.items():
            if bool(r.present) == pres and lo < r.m <= hi:
                out[cls][b].append(int(img))
    return out


def make_record(base: dict, cond: str, pos: int, new_id: int, sc: pd.DataFrame, coco: Coco, b: str) -> dict:
    r = json.loads(json.dumps(base))
    cls = r["cls"]
    old_id = r["image_ids"][pos]
    r["image_ids"][pos] = new_id
    r["image_paths"][pos] = sc.loc[(cls, new_id), "image_path"]
    pres = [coco.present(cls, i) for i in r["image_ids"]]
    r["present_positions"] = [k for k, p in enumerate(pres) if p]
    r["absent_positions"] = [k for k, p in enumerate(pres) if not p]
    r["area_ratios"] = [coco.area(cls, i) for i in r["image_ids"]]
    yes = all(pres)
    r["qtype"], r["answer"] = ("forall_yes", "Yes") if yes else ("forall_no", "No")
    r.update(qid=f"{base['qid']}__{cond}", base_qid=base["qid"], swap_group=base["pair_id"], cond=cond, swap_pos=pos,
             old_id=old_id, new_id=new_id, bin=b, s_old_ref=float(sc.loc[(cls, old_id), "m"]),
             s_new_ref=float(sc.loc[(cls, new_id), "m"]), dataset="swap_check")
    return r


def build(S: int, out: str, ann_dir: str = "annotations") -> dict:
    sc = load_scores(S, REF)
    P = pools(sc)
    coco = Coco(ann_dir)
    recs, skipped = [], Counter()
    for no, yes in base_pairs(S):
        rng = random.Random(f"swap|{no['pair_id']}")
        for base in (no, yes):
            r = json.loads(json.dumps(base))
            r.update(qid=f"{base['qid']}__C0", base_qid=base["qid"], swap_group=base["pair_id"], cond="C0", swap_pos=-1,
                     old_id=-1, new_id=-1, bin="", s_old_ref=float("nan"), s_new_ref=float("nan"), dataset="swap_check")
            recs.append(r)
        cx = no["absent_positions"][0]
        pos = {"present": rng.choice([k for k in range(no["N"]) if k != cx]), "cx": cx, "any": rng.randrange(yes["N"])}
        for cond, (which, kind, b) in CONDS.items():
            base = no if which == "no" else yes
            cand = [i for i in P[base["cls"]][b] if i not in set(base["image_ids"])]
            if not cand:
                skipped[(cond, base["N"])] += 1
                continue
            recs.append(make_record(base, cond, pos[kind], rng.choice(sorted(cand)), sc, coco, b))
    o = Path(out)
    o.mkdir(parents=True, exist_ok=True)
    qp = o / f"swap_s{S}.jsonl"
    write_jsonl(recs, qp)
    imgs = sorted({p for r in recs for p in r["image_paths"]})
    (o / f"images_s{S}.txt").write_text("\n".join(imgs) + "\n")
    D = pd.DataFrame(recs)
    man = dict(doc="docs/swap_check.md", created_by="python scripts/make_swap.py build", seed=S,
               created_kst=datetime.now(KST).strftime("%Y-%m-%d %H:%M"), ref_model=REF,
               bins={k: [v[0], v[1], v[2]] for k, v in BINS.items()}, conds=CONDS, rng="random.Random('swap|<pair_id>')",
               sources={"test": dict(path=f"data/splits/coco2017_seed{S}/test.jsonl",
                                     sha256=_sha(f"data/splits/coco2017_seed{S}/test.jsonl")),
                        "m1_ref": dict(path=M1.format(S=S, T=REF), sha256=_sha(M1.format(S=S, T=REF)))},
               counts={f"{c}_N{n}": int(((D.cond == c) & (D.N == n)).sum()) for c in ["C0", *CONDS] for n in NS},
               skipped={f"{c}_N{n}": v for (c, n), v in sorted(skipped.items())},
               n_records=len(recs), n_images=len(imgs),
               questions=dict(path=str(qp), sha256=_sha(qp)))
    (o / f"manifest_s{S}.json").write_text(json.dumps(man, ensure_ascii=False, indent=1, default=str))
    return man


def check(S: int, out: str, ann_dir: str = "annotations") -> list[str]:
    o = Path(out)
    man = json.loads((o / f"manifest_s{S}.json").read_text())
    qp = o / f"swap_s{S}.jsonl"
    errs = []
    if _sha(qp) != man["questions"]["sha256"]:
        errs.append("문항 파일 sha256 이 manifest 와 다름")
    R = read_jsonl(qp)
    base = {q["qid"]: q for q in read_jsonl(f"data/splits/coco2017_seed{S}/test.jsonl")}
    coco = Coco(ann_dir)
    sc = {T: load_scores(S, T) for T in MODELS}
    for r in R:
        b = base[r["base_qid"]]
        n = r["N"]
        if not (len(r["image_ids"]) == len(r["image_paths"]) == n == len(set(r["image_ids"]))):
            errs.append(f"{r['qid']}: 사진 수·중복")
        pres = [coco.present(r["cls"], i) for i in r["image_ids"]]
        if r["present_positions"] != [k for k, p in enumerate(pres) if p]:
            errs.append(f"{r['qid']}: present_positions 가 COCO 주석과 다름")
        if (r["answer"] == "Yes") != all(pres) or r["qtype"] != ("forall_yes" if all(pres) else "forall_no"):
            errs.append(f"{r['qid']}: 정답·qtype 이 COCO 주석과 다름")
        if r["question"] != b["question"] or r["cls"] != b["cls"] or n != b["N"]:
            errs.append(f"{r['qid']}: 질문·클래스·N 이 기반 문항과 다름")
        same = [k for k in range(n) if r["image_ids"][k] == b["image_ids"][k]]
        if r["cond"] == "C0":
            if len(same) != n:
                errs.append(f"{r['qid']}: C0 사진이 기반 문항과 다름")
        else:
            if len(same) != n - 1 or r["swap_pos"] in same or r["image_ids"][r["swap_pos"]] != r["new_id"]:
                errs.append(f"{r['qid']}: 바꾼 자리 외의 사진이 기반 문항과 다름")
            pr, lo, hi = BINS[r["bin"]]
            m = sc[REF].loc[(r["cls"], r["new_id"]), "m"]
            if coco.present(r["cls"], r["new_id"]) != pr or not (lo < m <= hi):
                errs.append(f"{r['qid']}: 넣은 사진이 구간 {r['bin']} 밖")
        for T, s in sc.items():
            missing = [i for i in r["image_ids"] if (r["cls"], i) not in s.index]
            if missing:
                errs.append(f"{r['qid']}: {T} m1 점수 없음 {missing[:3]}")
                break
    D = pd.DataFrame([r for r in R if r["cond"] != "C0"])
    D["ds"] = D.s_new_ref - D.s_old_ref
    pd.set_option("display.width", 200)
    print(f"문항 {len(R):,}개 (C0 {sum(r['cond'] == 'C0' for r in R)}), 사진 {man['n_images']:,}장, 건너뜀 {man['skipped']}")
    print("조건 × N 문항 수")
    print(pd.DataFrame(R).pivot_table(index="cond", columns="N", values="qid", aggfunc="count").fillna(0).astype(int).to_string())
    print("Δs (7B m1, 넣은 사진 − 뺀 사진) 중앙값 [5%, 95%]")
    q = D.groupby(["cond", "N"]).ds.describe(percentiles=[.05, .5, .95])[["count", "5%", "50%", "95%"]].round(2)
    print(q.to_string())
    print("정답 분포 (조건별 Yes 비율)")
    print(pd.DataFrame(R).assign(y=lambda d: d.answer == "Yes").groupby("cond").y.mean().round(2).to_string())
    return errs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build", "check"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="data/swap")
    ap.add_argument("--ann_dir", default="annotations")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        man = build(a.seed, a.out, a.ann_dir)
        print(json.dumps({k: man[k] for k in ("n_records", "n_images", "skipped", "questions")}, ensure_ascii=False, indent=1))
    else:
        errs = check(a.seed, a.out, a.ann_dir)
        print("\n".join(errs[:30]) if errs else "CHECK_OK")
        if errs:
            print(f"오류 {len(errs)}개")
            sys.exit(1)


if __name__ == "__main__":
    main()
