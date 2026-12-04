"""실험 D: 증거 구성비 교체 시퀀스 (docs/evidence_cd.md). 레포 루트에서:
  python scripts/make_composition.py build [seed=1]   # data/composition/composition_s{S}.jsonl, manifest_s{S}.json, images_s{S}.txt
  python scripts/make_composition.py check [seed=1]

- 시퀀스 = 기존 test 의 N=8 ∀ 최소 쌍 하나 (seed 당 100쌍 = 20개 클래스 × 5).
  k=0 은 그 쌍의 "모두 있음" 묶음, k=1 은 "한 장 없음" 묶음 그대로다 (사진, 자리, 순서가 같다).
  k=2..8 은 남은 있음 사진을 한 장씩 없음 사진으로 바꾼다. 사진 수는 늘 8장, 자리는 그대로, 인접한 구성은 한 자리만 다르다.
- 새 없음 사진: 5개 모델의 단일 사진 점수(m1)가 있고 COCO 주석상 그 클래스가 없는 test 사진. 클래스 안에서 한 번만 쓴다.
- 교체 순서: 첫 자리는 기존 쌍이 정한다. 나머지 7자리는 난수 random.Random('composition|<pair_id>') 로 후보 순열 200개를 뽑아
  (단계 × 자리) 횟수표가 가장 고르게 되는 것을 고른다.
- 같은 묶음에 All, Any 두 질문 (기존 문장 그대로). 모델 출력은 생성에 쓰지 않는다.
"""
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from make_polarity import Coco, m1_keys, question, read_jsonl  # noqa: E402

N = 8
OUT = Path("data/composition")


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def img_path(i: int) -> str:
    return f"val2017/{int(i):012d}.jpg"


def build(S: int) -> dict:
    Q = read_jsonl(f"data/splits/coco2017_seed{S}/test.jsonl")
    coco = Coco("annotations")
    keys, _ = m1_keys(S)
    fa = defaultdict(dict)
    for q in Q:
        if q["qtype"].startswith("forall") and q["N"] == N:
            fa[q["pair_id"]][q["qtype"]] = q
    absent = defaultdict(list)
    for (cls, img) in sorted(keys):
        if not coco.present(cls, int(img)):
            absent[cls].append(int(img))
    used = defaultdict(set)
    for pid, d in fa.items():                      # 기존 쌍의 없음 사진은 먼저 잡아 둔다
        no = d["forall_no"]
        used[no["cls"]].add(int(no["image_ids"][no["absent_positions"][0]]))
    count = [[0] * N for _ in range(N + 1)]        # count[단계][자리]
    items, seqs, cand_min = [], [], 10 ** 9
    per_cls = Counter()
    for pid in sorted(fa):
        yes, no = fa[pid]["forall_yes"], fa[pid]["forall_no"]
        cls = yes["cls"]
        j1 = no["absent_positions"][0]
        diff = [i for i in range(N) if yes["image_ids"][i] != no["image_ids"][i]]
        assert diff == [j1], pid
        rng = random.Random(f"composition|{pid}")
        cand = [i for i in absent[cls] if i not in used[cls] and i not in set(yes["image_ids"])]
        cand_min = min(cand_min, len(cand))
        extra = rng.sample(sorted(cand), N - 1)
        used[cls] |= set(extra)
        rest = [s for s in range(N) if s != j1]
        perms = [rng.sample(rest, N - 1) for _ in range(200)]
        best = min(perms, key=lambda p: sum(count[t + 2][s] ** 2 for t, s in enumerate(p)))
        order = [j1] + best
        new_ids = [int(no["image_ids"][j1])] + extra
        for t, s in enumerate(order):
            count[t + 1][s] += 1
        seq = f"coco2017-s{S}-comp-{cls.replace(' ', '_')}_seq{per_cls[cls]:02d}"
        per_cls[cls] += 1
        ids, areas = [int(i) for i in yes["image_ids"]], list(yes["area_ratios"])
        for k in range(N + 1):
            if k > 0:
                ids[order[k - 1]], areas[order[k - 1]] = new_ids[k - 1], 0.0
            ab = sorted(order[:k])
            pr = [i for i in range(N) if i not in ab]
            for qform, fam in (("all", "forall"), ("any", "exists")):
                ans = ("Yes" if k == 0 else "No") if qform == "all" else ("Yes" if k < N else "No")
                items.append(dict(
                    qid=f"{seq}_k{k}__{qform}", pair_id=seq, cls=cls, N=N, qtype=f"{fam}_{ans.lower()}",
                    question=question(qform, cls, N), answer=ans, image_ids=list(ids), image_paths=[img_path(i) for i in ids],
                    present_positions=pr, absent_positions=ab, area_ratios=list(areas), seed=f"coco2017-s{S}-test",
                    dataset="composition", split="test", qform=qform, family=fam, seq=seq, k=k,
                    swap_pos=order[k - 1] if k else None, new_id=new_ids[k - 1] if k else None, base_pair=pid,
                    base_qid=yes["qid"] if k == 0 else (no["qid"] if k == 1 else None)))
        seqs.append(dict(seq=seq, base_pair=pid, cls=cls, order=order, new_ids=new_ids))
    OUT.mkdir(parents=True, exist_ok=True)
    fq = OUT / f"composition_s{S}.jsonl"
    with open(fq, "w") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    imgs = sorted({p for it in items for p in it["image_paths"]})
    fi = OUT / f"images_s{S}.txt"
    fi.write_text("\n".join(imgs) + "\n")
    man = dict(doc="docs/evidence_cd.md", created_by=f"python scripts/make_composition.py build {S}", seed=S,
               created_kst=datetime.now(timezone(timedelta(hours=9))).strftime("%Y-%m-%d %H:%M"),
               rng="random.Random('composition|<pair_id>')", N=N, n_sequences=len(seqs), n_items=len(items),
               n_bundles=len(items) // 2, n_images=len(imgs), candidates_min=cand_min, step_slot_count=count[1:],
               sources=dict(test=dict(path=f"data/splits/coco2017_seed{S}/test.jsonl",
                                      sha256=sha(f"data/splits/coco2017_seed{S}/test.jsonl"))),
               files={fq.name: sha(fq), fi.name: sha(fi)}, sequences=seqs)
    (OUT / f"manifest_s{S}.json").write_text(json.dumps(man, ensure_ascii=False, indent=1))
    return man


def check(S: int) -> list[str]:
    err = []
    items = read_jsonl(OUT / f"composition_s{S}.jsonl")
    test = {q["qid"]: q for q in read_jsonl(f"data/splits/coco2017_seed{S}/test.jsonl")}
    coco = Coco("annotations")
    keys, _ = m1_keys(S)
    by = defaultdict(dict)
    for it in items:
        by[it["seq"]][(it["k"], it["qform"])] = it
    new_by_cls = defaultdict(list)
    for seq, d in sorted(by.items()):
        if len(d) != 2 * (N + 1):
            err.append(f"{seq}: 문항 수 {len(d)}")
            continue
        for k in range(N + 1):
            a, y = d[(k, "all")], d[(k, "any")]
            if a["image_ids"] != y["image_ids"]:
                err.append(f"{seq} k={k}: All 과 Any 의 묶음이 다름")
            if len(a["absent_positions"]) != k or len(a["present_positions"]) != N - k:
                err.append(f"{seq} k={k}: 없음 사진 수가 다름")
            for i, img in enumerate(a["image_ids"]):
                if (a["cls"], img) not in keys:
                    err.append(f"{seq} k={k}: 단일 사진 점수 없음 {img}")
                if coco.present(a["cls"], img) != (i in a["present_positions"]):
                    err.append(f"{seq} k={k}: 주석과 자리 표시가 다름 {img}")
            if a["answer"] != ("Yes" if k == 0 else "No") or y["answer"] != ("Yes" if k < N else "No"):
                err.append(f"{seq} k={k}: 정답이 다름")
            if k > 0:
                p = d[(k - 1, "all")]
                df = [i for i in range(N) if p["image_ids"][i] != a["image_ids"][i]]
                if df != [a["swap_pos"]]:
                    err.append(f"{seq} k={k}: 인접 구성이 한 자리만 다르지 않음 {df}")
                new_by_cls[a["cls"]].append(a["new_id"])
            if k <= 1:
                b = test[a["base_qid"]]
                if b["image_ids"] != a["image_ids"] or b["question"] != a["question"] or b["answer"] != a["answer"]:
                    err.append(f"{seq} k={k}: 기존 test 문항과 다름")
    for cls, v in new_by_cls.items():
        if len(v) != len(set(v)):
            err.append(f"{cls}: 없음 사진이 클래스 안에서 두 번 쓰임")
    cc = Counter(d[(0, "all")]["cls"] for d in by.values())
    if len(by) != 100 or set(cc.values()) != {5}:
        err.append(f"시퀀스 {len(by)}개, 클래스별 {sorted(set(cc.values()))}")
    return err


if __name__ == "__main__":
    cmd = sys.argv[1]
    S = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    if cmd == "build":
        m = build(S)
        print(f"seed {S}: 시퀀스 {m['n_sequences']}개, 묶음 {m['n_bundles']}개, 문항 {m['n_items']}개, 사진 {m['n_images']}장, "
              f"새 없음 사진 후보 최소 {m['candidates_min']}장")
        print("(단계 × 자리) 횟수, 단계 1..8:")
        for t, r in enumerate(m["step_slot_count"], 1):
            print(f"  {t}: {r}")
    e = check(S)
    print("점검:", "통과" if not e else f"오류 {len(e)}개")
    for x in e[:20]:
        print("  ", x)
    sys.exit(1 if e else 0)
