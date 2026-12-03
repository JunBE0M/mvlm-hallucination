"""극성 2×2 문항 생성과 점검 (docs/polarity_check.md). CPU, 레포 루트에서:

    python scripts/make_polarity.py build [--seed 1] [--out data/polarity]
    python scripts/make_polarity.py check [--seed 1] [--out data/polarity]

build
  - SA (부재가 결정): data/splits/coco2017_seed{S}/test.jsonl 의 ∀ 최소 쌍 그대로 (모두 있음 allP / 한 장 없음 oneN).
    (N=2 에서는 oneN 과 oneP 가 같은 구성(있음 1 + 없음 1)이다. 구성 이름은 묶음(SA/SB)을 따른다.)
  - SB (존재가 결정): 기존 exists_yes 문항(한 장 있음 oneP)에서 있는 사진 자리를 같은 클래스의 없는 사진으로
    바꾼 "모두 없음" 짝(allN)을 새로 만든다. 넣을 사진: COCO 주석상 그 클래스 없음, 그 문항에 없는 사진,
    5개 모델의 m1 점수가 있는 (클래스, 사진), 클래스 안에서 한 번만, 난수 random.Random('polarity|<qid>').
  - 질문 문형 (docs/polarity_check.md 1-2). 기존 결과가 있는 칸(All × SA, Any × oneP)은 다시 만들지 않는다.
      main: all × allN,  any × allN,  any × allP,  none_a × (SB + allP),  notall_a × (SA + allN)   -> 3,600문항
      aux : none_b × (SB + allP),  notall_b × (SA + allN)                                          -> 2,400문항
  - 출력: <out>/polarity_s{S}_main.jsonl, polarity_s{S}_aux.jsonl, manifest_s{S}.json, images_s{S}.txt
check
  - sha256, 정답 = COCO 주석에서 계산한 값, 바꾼 자리 외의 사진 = 기반 문항, 질문 문장 = 템플릿, 문항 수,
    새 짝의 사진 묶음이 어느 split 의 묶음과도 다름, 5개 모델의 m1 점수가 모든 (클래스, 사진)에 있음.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_swap import KST, M1, MODELS, Coco, _sha, load_scores  # noqa: E402
from src.data import read_jsonl, write_jsonl  # noqa: E402

NS = (2, 4, 6, 8)
SUFFIX = " Please answer with Yes or No."
TEMPLATES = {
    "all": "Is there a {obj} in all {N} images?",
    "any": "Is there a {obj} in any of the {N} images?",
    "none_a": "Is a {obj} absent from all {N} images?",
    "notall_a": "Is a {obj} absent from any of the {N} images?",
    "none_b": "Do none of the {N} images contain a {obj}?",
    "notall_b": "Is there any image among the {N} images that does not contain a {obj}?",
}
FAMILY = {"all": "forall", "any": "exists", "none_a": "none", "none_b": "none", "notall_a": "notall", "notall_b": "notall"}
# (문형, 사진 구성) -> 역할. 여기에 없는 조합은 만들지 않는다
MAIN = {("all", "allN"): "extreme", ("any", "allN"): "main", ("any", "allP"): "extreme",
        ("none_a", "oneP"): "main", ("none_a", "allN"): "main", ("none_a", "allP"): "extreme",
        ("notall_a", "allP"): "main", ("notall_a", "oneN"): "main", ("notall_a", "allN"): "extreme"}
AUX = {(f.replace("_a", "_b"), c): r for (f, c), r in MAIN.items() if f.endswith("_a")}
SPLITS = ("train", "val", "test", "test_extN", "test_unseen")


def answer(family: str, n_present: int, n: int) -> str:
    yes = {"forall": n_present == n, "exists": n_present > 0, "none": n_present == 0, "notall": n_present < n}[family]
    return "Yes" if yes else "No"


def question(qform: str, cls: str, n: int) -> str:
    return TEMPLATES[qform].format(obj=cls, N=n) + SUFFIX


def m1_keys(S: int) -> tuple[set, pd.DataFrame]:
    """5개 모델 모두에 m1 점수가 있는 (cls, image_id) 와 기준 표(image_path)."""
    ref = load_scores(S, MODELS[0])
    keys = set(ref.index)
    for T in MODELS[1:]:
        keys &= set(load_scores(S, T).index)
    return keys, ref


def make_partner(e: dict, new_id: int, path: str, coco: Coco) -> dict:
    """exists_yes 문항 e 의 있는 사진 자리를 없는 사진 new_id 로 바꾼 '모두 없음' 짝."""
    r = json.loads(json.dumps(e))
    pos = e["present_positions"][0]
    r["image_ids"][pos], r["image_paths"][pos] = new_id, path
    r["present_positions"], r["absent_positions"] = [], list(range(r["N"]))
    r["area_ratios"] = [coco.area(r["cls"], i) for i in r["image_ids"]]
    r.update(qid=e["qid"].replace("exists_yes", "exists_allN"), qtype="exists_no", answer="No",
             partner_of=e["qid"], swap_pos=pos, old_id=e["image_ids"][pos], new_id=new_id)
    return r


def variant(base: dict, qform: str, role: str, set_name: str, comp: str, pol_pair: str | None, decisive: int) -> dict:
    r = json.loads(json.dumps(base))
    fam = FAMILY[qform]
    ans = answer(fam, len(r["present_positions"]), r["N"])
    r.update(qid=f"{base['qid']}__{qform}", base_qid=base["qid"], question=question(qform, r["cls"], r["N"]), answer=ans,
             qtype=f"{fam}_{'yes' if ans == 'Yes' else 'no'}", qform=qform, family=fam, role=role, set=set_name, comp=comp,
             pol_pair=pol_pair, decisive_pos=decisive, pair_id=pol_pair, dataset="polarity_check")
    return r


def base_items(S: int, ann_dir: str = "annotations") -> tuple[list[dict], dict]:
    """SA·SB 의 기반 문항 (질문 문형을 붙이기 전). 각 dict 에 set, comp, pol_pair, decisive_pos 를 넣어 돌려준다."""
    Q = read_jsonl(f"data/splits/coco2017_seed{S}/test.jsonl")
    coco = Coco(ann_dir)
    keys, ref = m1_keys(S)
    items = []
    fa = defaultdict(dict)
    for q in Q:
        if q["qtype"].startswith("forall"):
            fa[q["pair_id"]][q["qtype"]] = q
    for pid, d in sorted(fa.items()):
        cx = d["forall_no"]["absent_positions"][0]
        items.append(dict(base=d["forall_yes"], set="SA", comp="allP", pol_pair=pid, decisive_pos=cx))
        items.append(dict(base=d["forall_no"], set="SA", comp="oneN", pol_pair=pid, decisive_pos=cx))
    absent = defaultdict(list)          # 클래스별 후보: 주석상 없음 + m1 점수 5개 모델
    for (cls, img) in sorted(keys):
        if not coco.present(cls, int(img)):
            absent[cls].append(int(img))
    seen = set()
    for sp in SPLITS:
        p = Path(f"data/splits/coco2017_seed{S}/{sp}.jsonl")
        if p.exists():
            seen |= {(q["cls"], tuple(sorted(q["image_ids"]))) for q in read_jsonl(p)}
    used = defaultdict(set)
    stats = Counter()
    for e in sorted((q for q in Q if q["qtype"] == "exists_yes"), key=lambda q: q["qid"]):
        assert len(e["present_positions"]) == 1, e["qid"]
        rng = random.Random(f"polarity|{e['qid']}")
        cand = [i for i in absent[e["cls"]] if i not in set(e["image_ids"]) and i not in used[e["cls"]]]
        rng.shuffle(cand)
        new_id = next((i for i in cand if (e["cls"], tuple(sorted(
            [i if k == e["present_positions"][0] else x for k, x in enumerate(e["image_ids"])]))) not in seen), None)
        if new_id is None:
            raise RuntimeError(f"{e['qid']}: 넣을 없는 사진 후보가 없음")
        used[e["cls"]].add(new_id)
        part = make_partner(e, new_id, ref.loc[(e["cls"], new_id), "image_path"], coco)
        seen.add((part["cls"], tuple(sorted(part["image_ids"]))))
        pid = f"{e['qid']}__polpair"
        pos = e["present_positions"][0]
        items.append(dict(base=e, set="SB", comp="oneP", pol_pair=pid, decisive_pos=pos))
        items.append(dict(base=part, set="SB", comp="allN", pol_pair=pid, decisive_pos=pos))
        stats["candidates_min"] = min(stats.get("candidates_min", 10 ** 9), len(cand))
    return items, dict(candidates_min=stats["candidates_min"], n_absent_pool={c: len(v) for c, v in sorted(absent.items())})


def build(S: int, out: str, ann_dir: str = "annotations") -> dict:
    items, info = base_items(S, ann_dir)
    files = {}
    for name, table in (("main", MAIN), ("aux", AUX)):
        recs = [variant(it["base"], qf, role, it["set"], it["comp"], it["pol_pair"], it["decisive_pos"])
                for it in items for (qf, comp), role in table.items() if comp == it["comp"]]
        files[name] = recs
    o = Path(out)
    o.mkdir(parents=True, exist_ok=True)
    man_files = {}
    for name, recs in files.items():
        p = o / f"polarity_s{S}_{name}.jsonl"
        write_jsonl(recs, p)
        D = pd.DataFrame(recs)
        man_files[name] = dict(path=str(p), sha256=_sha(p), n_records=len(recs),
                               counts={f"{f}|{c}|{r}": int(n) for (f, c, r), n in D.groupby(["qform", "comp", "role"]).size().items()},
                               yes_ratio={f: round(float((g.answer == "Yes").mean()), 3) for f, g in D.groupby("qform")})
    imgs = sorted({p for recs in files.values() for r in recs for p in r["image_paths"]})
    (o / f"images_s{S}.txt").write_text("\n".join(imgs) + "\n")
    test = f"data/splits/coco2017_seed{S}/test.jsonl"
    man = dict(doc="docs/polarity_check.md", created_by="python scripts/make_polarity.py build", seed=S,
               created_kst=datetime.now(KST).strftime("%Y-%m-%d %H:%M"), templates=TEMPLATES, suffix=SUFFIX,
               rng="random.Random('polarity|<exists_yes qid>')", models_with_m1=list(MODELS),
               sources={"test": dict(path=test, sha256=_sha(test)),
                        "m1": {T: _sha(M1.format(S=S, T=T)) for T in MODELS}},
               n_pairs=dict(SA=sum(it["set"] == "SA" for it in items) // 2, SB=sum(it["set"] == "SB" for it in items) // 2),
               new_partners=[dict(qid=it["base"]["qid"], partner_of=it["base"]["partner_of"], swap_pos=it["base"]["swap_pos"],
                                  old_id=it["base"]["old_id"], new_id=it["base"]["new_id"])
                             for it in items if it["comp"] == "allN"],
               pool=info, n_images=len(imgs), files=man_files)
    (o / f"manifest_s{S}.json").write_text(json.dumps(man, ensure_ascii=False, indent=1, default=str))
    return man


def check(S: int, out: str, ann_dir: str = "annotations") -> list[str]:
    o = Path(out)
    man = json.loads((o / f"manifest_s{S}.json").read_text())
    coco = Coco(ann_dir)
    keys, _ = m1_keys(S)
    test = {q["qid"]: q for q in read_jsonl(f"data/splits/coco2017_seed{S}/test.jsonl")}
    old_bundles = set()
    for sp in SPLITS:
        p = Path(f"data/splits/coco2017_seed{S}/{sp}.jsonl")
        if p.exists():
            old_bundles |= {(q["cls"], tuple(sorted(q["image_ids"]))) for q in read_jsonl(p)}
    errs, R = [], []
    for name, table in (("main", MAIN), ("aux", AUX)):
        p = o / f"polarity_s{S}_{name}.jsonl"
        if _sha(p) != man["files"][name]["sha256"]:
            errs.append(f"{name}: 문항 파일 sha256 이 manifest 와 다름")
        recs = read_jsonl(p)
        R += recs
        want = 400 * len(table)   # (문형, 구성) 조합마다 400문항
        if len(recs) != want:
            errs.append(f"{name}: 문항 수 {len(recs)} != {want}")
        for r in recs:
            if (r["qform"], r["comp"]) not in table or table[(r["qform"], r["comp"])] != r["role"]:
                errs.append(f"{r['qid']}: 문형 × 구성 조합이 표에 없음")
    if len({r["qid"] for r in R}) != len(R):
        errs.append("qid 중복")
    partners = {}
    for r in R:
        n = r["N"]
        pres = [coco.present(r["cls"], i) for i in r["image_ids"]]
        if not (len(r["image_ids"]) == len(r["image_paths"]) == n == len(set(r["image_ids"]))):
            errs.append(f"{r['qid']}: 사진 수·중복")
        if r["present_positions"] != [k for k, p in enumerate(pres) if p] or \
                r["absent_positions"] != [k for k, p in enumerate(pres) if not p]:
            errs.append(f"{r['qid']}: 있음·없음 자리가 COCO 주석과 다름")
        if r["answer"] != answer(r["family"], sum(pres), n) or r["qtype"] != f"{r['family']}_{r['answer'].lower()}":
            errs.append(f"{r['qid']}: 정답·qtype 이 COCO 주석에서 계산한 값과 다름")
        if r["question"] != question(r["qform"], r["cls"], n):
            errs.append(f"{r['qid']}: 질문 문장이 템플릿과 다름")
        if r["comp"] != {n: "allP", 0: "allN"}.get(sum(pres), "oneN" if r["set"] == "SA" else "oneP"):
            errs.append(f"{r['qid']}: 구성(comp) 표기가 사진과 다름")
        if any((r["cls"], i) not in keys for i in r["image_ids"]):
            errs.append(f"{r['qid']}: 5개 모델 m1 점수가 없는 사진")
        if r["base_qid"] in test:
            b = test[r["base_qid"]]
            if r["image_ids"] != b["image_ids"] or r["cls"] != b["cls"] or n != b["N"]:
                errs.append(f"{r['qid']}: 기반 문항과 사진·클래스·N 이 다름")
        else:
            partners[r["base_qid"]] = r
    for bq, r in sorted(partners.items()):
        e = test.get(r["partner_of"])
        if e is None or e["qtype"] != "exists_yes":
            errs.append(f"{bq}: 짝의 기준 문항이 exists_yes 가 아님")
            continue
        pos = r["swap_pos"]
        same = [k for k in range(r["N"]) if r["image_ids"][k] == e["image_ids"][k]]
        if len(same) != r["N"] - 1 or pos in same or pos != e["present_positions"][0] or r["image_ids"][pos] != r["new_id"]:
            errs.append(f"{bq}: 바꾼 자리 외의 사진이 기준 문항과 다름")
        if coco.present(r["cls"], r["new_id"]):
            errs.append(f"{bq}: 넣은 사진에 객체가 있음")
        if (r["cls"], tuple(sorted(r["image_ids"]))) in old_bundles:
            errs.append(f"{bq}: 사진 묶음이 기존 split 의 묶음과 같음")
    if len(partners) != 400:
        errs.append(f"새 짝 수 {len(partners)} != 400")
    by_cls = Counter((r["cls"], r["new_id"]) for r in partners.values())
    if any(v > 1 for v in by_cls.values()):
        errs.append("같은 클래스에서 넣은 사진을 두 번 씀")
    D = pd.DataFrame(R)
    # any 의 정답 Yes 쪽(oneP)은 기존 test 결과를 쓰므로 이 파일에 없다 -> 쌍 확인에서 뺀다
    pairs = D[(D.role == "main") & (D.qform != "any")].groupby(["qform", "pol_pair"]).answer.nunique()
    if not (pairs == 2).all():
        errs.append(f"본 칸에서 Yes/No 가 한 쌍을 이루지 않는 pol_pair {int((pairs != 2).sum())}개")
    pd.set_option("display.width", 200)
    print(f"seed {S}: 문항 {len(R):,}개 (main {man['files']['main']['n_records']:,}, aux {man['files']['aux']['n_records']:,}), "
          f"사진 {man['n_images']:,}장, 새 짝 {len(partners)}개, 후보 최소 {man['pool']['candidates_min']}장")
    print("문형 × 구성 문항 수 (역할)")
    print(D.groupby(["qform", "comp", "role"]).size().unstack("comp").fillna(0).astype(int).to_string())
    print("문형별 정답 Yes 비율:", {f: round(float((g.answer == "Yes").mean()), 2) for f, g in D.groupby("qform")})
    print("N 별 문항 수:", D.groupby("N").size().to_dict())
    return errs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build", "check"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="data/polarity")
    ap.add_argument("--ann_dir", default="annotations")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        man = build(a.seed, a.out, a.ann_dir)
        print(json.dumps({k: man[k] for k in ("n_pairs", "n_images")} | {n: {k: f[k] for k in ("path", "sha256", "n_records")}
                                                                       for n, f in man["files"].items()}, ensure_ascii=False, indent=1))
    else:
        errs = check(a.seed, a.out, a.ann_dir)
        print("\n".join(errs[:30]) if errs else "CHECK_OK")
        if errs:
            print(f"오류 {len(errs)}개")
            sys.exit(1)


if __name__ == "__main__":
    main()
