"""Open Images V7 Test 외부 재현용 사진 풀과 문항 생성 (docs/openimages_check.md). CPU, 레포 루트에서:

    python scripts/make_openimages.py pools [--meta data/openimages/meta] [--out data/openimages]
    python scripts/make_openimages.py build [--seeds 1 2 3] [--out data/openimages]
    python scripts/make_openimages.py check [--seeds 1 2 3] [--out data/openimages]

사진은 받지 않는다. 주석 파일(META)만으로 풀과 문항을 만든다.

pools  클래스별 있음(P)·없음(N) 풀 -> <out>/pools.json, pools_report.txt
  - 쓸 수 있는 사진: Rotation = 0 이고, Flickr 사진 번호가 COCO 2017 (train + val) 과 겹치지 않는 Open Images V7 Test 사진.
  - P: 사람이 검증한 있음 라벨 (Confidence = 1) 이고, 그 클래스의 실물 상자 (IsDepiction = 0, IsInside = 0) 가 하나 이상.
       면적 비율 = 실물 상자 가운데 최대 (폭 × 높이, 사진 대비). COCO 쪽 정의 (bbox 최대 면적 비율) 와 같다.
  - N: 사람이 검증한 없음 라벨 (Confidence = 0). 다음은 뺀다: 같은 클래스의 있음 라벨이나 상자가 있는 사진,
       계층상 하위 클래스·부분 (예: Person 의 Man, Human face) 의 있음 라벨이나 상자가 있는 사진.
  - 모델의 출력은 풀을 만드는 데 쓰지 않는다 (어려운 없음 사진을 모델 기준으로 빼지 않는다).
build  seed 마다 문항 -> <out>/oi_s{S}_main.jsonl (본 칸), oi_s{S}_extreme.jsonl (문장 이해 점검용, 선택), manifest_s{S}.json, images_s{S}.txt
  - 칸 = (클래스 12, N 2·4·6·8). 칸마다 부재 중심 최소 쌍 5개 (SA: 모두 있음 allP 대 한 장 없음 oneN),
    존재 중심 최소 쌍 5개 (SB: 한 장 있음 oneP 대 모두 없음 allN). 쌍은 결정적인 한 장만 다르다.
  - 사진 뽑기는 COCO 분할 (src/data.py generate_questions) 과 같은 방식이다: 문항마다 클래스 풀에서 무작위로 뽑고,
    같은 seed 안에서 같은 사진이 다른 묶음에 다시 쓰일 수 있으며, 같은 사진 묶음은 seed 안에서 한 번만 나온다. seed 사이에는 풀이 같다.
  - 결정적인 사진의 자리: (seed, 묶음 종류, N) 마다 60쌍에 자리 0..N−1 을 고르게 나눈다 (COCO 분할은 문항마다 무작위였다).
  - 질문 문형은 극성 2×2 의 주 문형 그대로 (scripts/make_polarity.py 의 TEMPLATES): SA 에 All·NotAll, SB 에 Any·None.
  - extreme: 문장 이해 점검 (모두 있음 대 모두 없음) 에 필요한 나머지 칸 (All·NotAll × allN, Any·None × allP).
check  sha256, 정답 = 풀에서 다시 계산한 값, 쌍이 한 장만 다름, 자리 균등, 문항 수, 묶음 중복 없음, 풀 규칙 위반 없음.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.data import read_jsonl, write_jsonl  # noqa: E402

KST = timezone(timedelta(hours=9))
# COCO 이름 -> Open Images 표시 이름. 질문 문장에는 COCO 이름을 그대로 쓴다 (기존 문항과 같은 문장)
CLASSES = {"person": "Person", "car": "Car", "airplane": "Airplane", "boat": "Boat", "dog": "Dog", "horse": "Horse",
           "motorcycle": "Motorcycle", "train": "Train", "cat": "Cat", "laptop": "Laptop", "tv": "Television", "bus": "Bus"}
NS = (2, 4, 6, 8)
N_PAIRS = 5
IMAGE_DIR = "openimages_v7/test"
META = {
    "labels": ("oidv7-test-annotations-human-imagelabels.csv", "https://storage.googleapis.com/openimages/v7/oidv7-test-annotations-human-imagelabels.csv"),
    "boxes": ("test-annotations-bbox.csv", "https://storage.googleapis.com/openimages/v5/test-annotations-bbox.csv"),
    "images": ("test-images-with-rotation.csv", "https://storage.googleapis.com/openimages/2018_04/test/test-images-with-rotation.csv"),
    "classes": ("class-descriptions-boxable.csv", "https://storage.googleapis.com/openimages/v5/class-descriptions-boxable.csv"),
    "hierarchy": ("bbox_labels_600_hierarchy.json", "https://storage.googleapis.com/openimages/2018_04/bbox_labels_600_hierarchy.json"),
}
MAIN = {"SA": ("all", "notall_a"), "SB": ("any", "none_a")}
EXTREME = {("all", "allN"), ("notall_a", "allN"), ("any", "allP"), ("none_a", "allP")}


def _sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def flickr_id(url) -> str | None:
    m = re.match(r"(\d+)_", str(url).rsplit("/", 1)[-1])
    return m.group(1) if m else None


def descendants(tree: dict, mid: str) -> list[str]:
    """계층에서 mid 의 하위 클래스와 부분 (자손 전체)."""
    def find(node):
        if node["LabelName"] == mid:
            return node
        for k in ("Subcategory", "Part"):
            for ch in node.get(k, []):
                r = find(ch)
                if r:
                    return r
        return None

    def walk(node):
        out = []
        for k in ("Subcategory", "Part"):
            for ch in node.get(k, []):
                out.append(ch["LabelName"])
                out += walk(ch)
        return out
    node = find(tree)
    return walk(node) if node else []


# ------------------------------------------------------------------ pools
def pools(meta: str, out: str, coco_ann: str) -> dict:
    import pandas as pd
    M = Path(meta)
    names = dict(pd.read_csv(M / META["classes"][0], header=None).values)
    mid = {v: k for k, v in names.items()}
    tree = json.load(open(M / META["hierarchy"][0]))
    desc = {c: descendants(tree, mid[o]) for c, o in CLASSES.items()}
    need = {mid[o] for o in CLASSES.values()} | {m for v in desc.values() for m in v}
    L = pd.read_csv(M / META["labels"][0])
    n_images_labeled = int(L.ImageID.nunique())
    L = L[L.LabelName.isin(need)]
    B = pd.read_csv(M / META["boxes"][0])
    B = B[B.LabelName.isin(need)].copy()
    B["area"] = (B.XMax - B.XMin) * (B.YMax - B.YMin)
    I = pd.read_csv(M / META["images"][0])
    I["flickr"] = I.OriginalURL.map(flickr_id)
    coco_ids = set()
    for sp in ("train2017", "val2017"):
        J = json.load(open(Path(coco_ann) / f"instances_{sp}.json"))
        coco_ids |= {flickr_id(im.get("flickr_url", "")) for im in J["images"]}
    coco_ids.discard(None)
    overlap = sorted(I[I.flickr.isin(coco_ids)].ImageID)
    rot0 = set(I[I.Rotation == 0].ImageID)
    eligible = rot0 - set(overlap)
    info = I.set_index("ImageID")
    out_cls, rows = {}, []
    for c, o in CLASSES.items():
        m = mid[o]
        l = L[L.LabelName == m]
        pos, neg = set(l[l.Confidence == 1].ImageID), set(l[l.Confidence == 0].ImageID)
        b = B[B.LabelName == m]
        real = b[(b.IsDepiction == 0) & (b.IsInside == 0)]
        area = real.groupby("ImageID").area.max()
        boxed, real_ids = set(b.ImageID), set(area.index)
        dl = L[L.LabelName.isin(desc[c]) & (L.Confidence == 1)]
        kids = set(dl.ImageID) | set(B[B.LabelName.isin(desc[c])].ImageID)
        P0 = pos & real_ids
        P = sorted((P0 - neg) & eligible)
        N0 = neg - pos - boxed
        N1 = N0 - kids
        Nn = sorted(N1 & eligible)
        out_cls[c] = dict(oi_name=o, mid=m, descendants=[names[x] for x in desc[c]],
                          P={i: round(float(area[i]), 6) for i in P}, N=Nn)
        rows.append(dict(cls=c, oi=o, 있음_라벨=len(pos), 실물_상자_있음=len(P0), 있음_풀=len(P),
                         없음_라벨=len(neg), 있음과_겹침=len(neg & pos), 같은_클래스_상자=len((neg - pos) & boxed),
                         하위·부분_있음=len(N0 & kids), 충돌_제외_뒤=len(N1), 없음_풀=len(Nn),
                         회전_제외_P=len(P0 - rot0), 회전_제외_N=len(N1 - rot0), COCO_겹침_P=len(P0 & set(overlap)), COCO_겹침_N=len(N1 & set(overlap)),
                         면적_중앙값=round(float(area.reindex(P).median()), 3), 면적_5pct_미만=round(float((area.reindex(P) < 0.05).mean()), 3)))
    T = pd.DataFrame(rows)
    o = Path(out)
    o.mkdir(parents=True, exist_ok=True)
    used = sorted({i for v in out_cls.values() for i in list(v["P"]) + v["N"]})
    res = dict(doc="docs/openimages_check.md", created_by="python scripts/make_openimages.py pools",
               created_kst=datetime.now(KST).strftime("%Y-%m-%d %H:%M"), source="Open Images V7 Test",
               meta={k: dict(file=f, url=u, sha256=_sha(M / f)) for k, (f, u) in META.items()},
               rules=dict(eligible="Rotation == 0 이고 Flickr 사진 번호가 COCO 2017 train+val 과 겹치지 않음",
                          P="Confidence == 1 이고 실물 상자 (IsDepiction == 0, IsInside == 0) 가 하나 이상",
                          N="Confidence == 0. 같은 클래스의 있음 라벨·상자, 하위 클래스·부분의 있음 라벨·상자가 있으면 제외"),
               n_test_images=int(len(I)), n_images_with_labels=n_images_labeled, rotation_zero=len(rot0),
               coco_overlap=dict(n=len(overlap), image_ids=overlap, coco_images=len(coco_ids)),
               original_md5_duplicates=int(I.OriginalMD5.duplicated().sum()),
               counts=T.set_index("cls").to_dict("index"), classes=out_cls,
               pool_images=len(used), pool_original_bytes=int(info.loc[used, "OriginalSize"].sum()))
    (o / "pools.json").write_text(json.dumps(res, ensure_ascii=False))
    pd.set_option("display.width", 320)
    pd.set_option("display.max_columns", 40)
    rep = [f"Open Images V7 Test: 사진 {len(I):,}장, Rotation = 0 인 사진 {len(rot0):,}장, COCO 2017 (train+val {len(coco_ids):,}장) 과 Flickr 번호가 겹치는 사진 {len(overlap)}장",
           T.to_string(index=False),
           f"풀에 들어간 서로 다른 사진 {len(used):,}장"]
    (o / "pools_report.txt").write_text("\n".join(rep) + "\n", encoding="utf-8")
    print("\n".join(rep))
    return res


# ------------------------------------------------------------------ build
def balanced_positions(n: int, N: int, rng: random.Random) -> list[int]:
    """n 개 쌍에 자리 0..N−1 을 고르게 (차이 최대 1). 어느 자리가 한 번 더 나오는지는 무작위."""
    off = rng.randrange(N)
    pos = [(i + off) % N for i in range(n)]
    rng.shuffle(pos)
    return pos


def base_bundles(S: int, P: dict[str, list[str]], Nn: dict[str, list[str]], classes=None, n_pairs: int = N_PAIRS) -> list[dict]:
    """문형을 붙이기 전의 사진 묶음. 각 dict: cls, N, set, comp, ids, pol_pair, decisive_pos, k."""
    classes = list(classes or CLASSES)
    pos = {(st, N): balanced_positions(len(classes) * n_pairs, N, random.Random(f"oiv7-s{S}|pos|{st}|{N}")) for st in ("SA", "SB") for N in NS}
    seen: set = set()
    out = []

    def fresh(cls, ids):
        key = (cls, tuple(sorted(ids)))
        if key in seen or len(set(ids)) != len(ids):
            return False
        seen.add(key)
        return True

    for ci, cls in enumerate(classes):
        p_pool, n_pool = P[cls], Nn[cls]
        tag = cls.replace(" ", "_")
        used_swap: set = set()
        for N in NS:
            if len(p_pool) < N or len(n_pool) < N + 1:
                raise RuntimeError(f"{cls} N={N}: 풀이 모자람 (P {len(p_pool)}, N {len(n_pool)})")
            rng = random.Random(f"oiv7-s{S}|{cls}|{N}")
            for k in range(n_pairs):                       # SA: 모두 있음 / 한 장 없음
                p = pos[("SA", N)][ci * n_pairs + k]
                for _ in range(1000):
                    yes = rng.sample(p_pool, N)
                    no = list(yes)
                    no[p] = rng.choice(n_pool)
                    if (cls, tuple(sorted(yes))) not in seen and (cls, tuple(sorted(no))) not in seen:
                        break
                else:
                    raise RuntimeError(f"{cls} N={N} SA: 새 묶음을 만들지 못함")
                assert fresh(cls, yes) and fresh(cls, no)
                pid = f"oiv7-s{S}-test-{tag}_N{N}_SA{k:04d}"
                out.append(dict(cls=cls, N=N, set="SA", comp="allP", ids=yes, pol_pair=pid, decisive_pos=p, k=k))
                out.append(dict(cls=cls, N=N, set="SA", comp="oneN", ids=no, pol_pair=pid, decisive_pos=p, k=k))
            for k in range(n_pairs):                       # SB: 한 장 있음 / 모두 없음
                p = pos[("SB", N)][ci * n_pairs + k]
                for _ in range(1000):
                    one = rng.sample(n_pool, N - 1)
                    one.insert(p, rng.choice(p_pool))
                    cand = [i for i in n_pool if i not in set(one) and i not in used_swap]
                    if not cand:                           # 풀이 작은 클래스: 바꿔 넣는 사진을 한 번만 쓰는 규칙을 푼다
                        cand = [i for i in n_pool if i not in set(one)]
                    alln = list(one)
                    alln[p] = rng.choice(cand)
                    if (cls, tuple(sorted(one))) not in seen and (cls, tuple(sorted(alln))) not in seen:
                        break
                else:
                    raise RuntimeError(f"{cls} N={N} SB: 새 묶음을 만들지 못함")
                assert fresh(cls, one) and fresh(cls, alln)
                used_swap.add(alln[p])
                pid = f"oiv7-s{S}-test-{tag}_N{N}_SB{k:04d}"
                out.append(dict(cls=cls, N=N, set="SB", comp="oneP", ids=one, pol_pair=pid, decisive_pos=p, k=k))
                out.append(dict(cls=cls, N=N, set="SB", comp="allN", ids=alln, pol_pair=pid, decisive_pos=p, k=k))
    return out


def records(S: int, bundles: list[dict], area: dict[str, dict[str, float]], which: str) -> list[dict]:
    from make_polarity import FAMILY, answer, question      # 문형과 정답 규칙은 COCO 극성 문항과 같은 코드
    out = []
    for b in bundles:
        cls, N, ids = b["cls"], b["N"], b["ids"]
        pres = [k for k, i in enumerate(ids) if i in area[cls]]
        base_qid = f"{b['pol_pair']}_{b['comp']}"
        forms = MAIN[b["set"]] if which == "main" else tuple(f for f, c in sorted(EXTREME) if c == b["comp"])
        for qf in forms:
            fam = FAMILY[qf]
            ans = answer(fam, len(pres), N)
            out.append(dict(qid=f"{base_qid}__{qf}", pair_id=b["pol_pair"], cls=cls, N=N, qtype=f"{fam}_{ans.lower()}",
                            question=question(qf, cls, N), answer=ans, image_ids=ids, image_paths=[f"{IMAGE_DIR}/{i}.jpg" for i in ids],
                            present_positions=pres, absent_positions=[k for k in range(N) if k not in pres],
                            area_ratios=[area[cls].get(i, 0.0) for i in ids], seed=f"oiv7-s{S}-test", dataset="openimages_v7", split="test",
                            base_qid=base_qid, qform=qf, family=fam, role="main" if which == "main" else "extreme", set=b["set"],
                            comp=b["comp"], pol_pair=b["pol_pair"], decisive_pos=b["decisive_pos"]))
    return out


def load_pools(out: str) -> tuple[dict, dict, dict, dict]:
    pj = json.loads((Path(out) / "pools.json").read_text())
    P = {c: sorted(v["P"]) for c, v in pj["classes"].items()}
    Nn = {c: sorted(v["N"]) for c, v in pj["classes"].items()}
    area = {c: v["P"] for c, v in pj["classes"].items()}
    return pj, P, Nn, area


def build(S: int, out: str) -> dict:
    pj, P, Nn, area = load_pools(out)
    bundles = base_bundles(S, P, Nn)
    o = Path(out)
    files = {}
    for which in ("main", "extreme"):
        recs = records(S, bundles, area, which)
        p = o / f"oi_s{S}_{which}.jsonl"
        write_jsonl(recs, p)
        files[which] = dict(path=str(p), sha256=_sha(p), n_records=len(recs),
                            counts={f"{k[0]}|{k[1]}": v for k, v in sorted(Counter((r["qform"], r["comp"]) for r in recs).items())})
    imgs = sorted({i for b in bundles for i in b["ids"]})
    (o / f"images_s{S}.txt").write_text("\n".join(f"{IMAGE_DIR}/{i}.jpg" for i in imgs) + "\n")
    uses = Counter(i for b in bundles for i in b["ids"])
    per_cls = defaultdict(set)
    for b in bundles:
        per_cls[b["cls"]] |= set(b["ids"])
    man = dict(doc="docs/openimages_check.md", created_by="python scripts/make_openimages.py build", seed=S,
               created_kst=datetime.now(KST).strftime("%Y-%m-%d %H:%M"), pools_sha256=_sha(o / "pools.json"),
               rng="random.Random('oiv7-s{S}|{cls}|{N}'), 자리는 random.Random('oiv7-s{S}|pos|{SA|SB}|{N}')",
               n_pairs=dict(SA=sum(b["comp"] == "allP" for b in bundles), SB=sum(b["comp"] == "oneP" for b in bundles)),
               n_bundles=len(bundles), n_images=len(imgs), max_uses_per_image=max(uses.values()),
               images_used_once=sum(v == 1 for v in uses.values()), images_per_class={c: len(v) for c, v in sorted(per_cls.items())},
               decisive_positions={f"{st}|N{N}": dict(sorted(Counter(b["decisive_pos"] for b in bundles if b["set"] == st and b["N"] == N
                                                                    and b["comp"] in ("allP", "oneP")).items()))
                                   for st in ("SA", "SB") for N in NS},
               files=files)
    (o / f"manifest_s{S}.json").write_text(json.dumps(man, ensure_ascii=False, indent=1))
    return man


# ------------------------------------------------------------------ check
def check(S: int, out: str) -> list[str]:
    from make_polarity import FAMILY, answer, question
    pj, P, Nn, area = load_pools(out)
    o = Path(out)
    man = json.loads((o / f"manifest_s{S}.json").read_text())
    errs = []
    if man["pools_sha256"] != _sha(o / "pools.json"):
        errs.append("pools.json 이 문항을 만든 뒤에 바뀜")
    overlap = set(pj["coco_overlap"]["image_ids"])
    Pset, Nset = {c: set(v) for c, v in P.items()}, {c: set(v) for c, v in Nn.items()}
    for c in CLASSES:
        if Pset[c] & Nset[c]:
            errs.append(f"{c}: 있음 풀과 없음 풀이 겹침")
        if (Pset[c] | Nset[c]) & overlap:
            errs.append(f"{c}: COCO 와 겹치는 사진이 풀에 있음")
    n_cell = len(CLASSES) * len(NS) * N_PAIRS
    R = {}
    for which, want in (("main", n_cell * 2 * 2 * 2), ("extreme", n_cell * 2 * 2)):
        p = o / f"oi_s{S}_{which}.jsonl"
        if _sha(p) != man["files"][which]["sha256"]:
            errs.append(f"{which}: 문항 파일 sha256 이 manifest 와 다름")
        R[which] = read_jsonl(p)
        if len(R[which]) != want:
            errs.append(f"{which}: 문항 수 {len(R[which])} != {want}")
    allr = R["main"] + R["extreme"]
    if len({r["qid"] for r in allr}) != len(allr):
        errs.append("qid 중복")
    bundles = {}
    for r in allr:
        c, n, ids = r["cls"], r["N"], r["image_ids"]
        pres = [k for k, i in enumerate(ids) if i in Pset[c]]
        if not (len(ids) == len(r["image_paths"]) == n == len(set(ids))):
            errs.append(f"{r['qid']}: 사진 수·중복")
        if any(i not in Pset[c] and i not in Nset[c] for i in ids):
            errs.append(f"{r['qid']}: 풀에 없는 사진")
        if r["present_positions"] != pres or r["absent_positions"] != [k for k in range(n) if k not in pres]:
            errs.append(f"{r['qid']}: 있음·없음 자리가 풀과 다름")
        if r["answer"] != answer(FAMILY[r["qform"]], len(pres), n) or r["qtype"] != f"{r['family']}_{r['answer'].lower()}":
            errs.append(f"{r['qid']}: 정답·qtype 이 다름")
        if r["question"] != question(r["qform"], c, n):
            errs.append(f"{r['qid']}: 질문 문장이 템플릿과 다름")
        want_comp = {n: "allP", 0: "allN"}.get(len(pres), "oneN" if r["set"] == "SA" else "oneP")
        if n == 2 and len(pres) == 1:
            want_comp = "oneN" if r["set"] == "SA" else "oneP"
        if r["comp"] != want_comp:
            errs.append(f"{r['qid']}: 구성 표기가 사진과 다름")
        bundles.setdefault((r["pol_pair"], r["comp"]), (c, n, tuple(ids), r["decisive_pos"], r["set"]))
    by_pair = defaultdict(dict)
    for (pid, comp), v in bundles.items():
        by_pair[pid][comp] = v
    if len(by_pair) != n_cell * 2:
        errs.append(f"최소 쌍 수 {len(by_pair)} != {n_cell * 2}")
    seen = Counter()
    for pid, d in by_pair.items():
        if len(d) != 2:
            errs.append(f"{pid}: 쌍이 두 묶음이 아님")
            continue
        (a, b) = d.values()
        diff = [k for k in range(a[1]) if a[2][k] != b[2][k]]
        if diff != [a[3]] or a[3] != b[3]:
            errs.append(f"{pid}: 두 묶음이 결정적인 자리 한 곳만 다르지 않음")
        for v in d.values():
            seen[(v[0], tuple(sorted(v[2])))] += 1
    if any(v > 1 for v in seen.values()):
        errs.append("같은 클래스에서 같은 사진 묶음이 두 번 나옴")
    for st in ("SA", "SB"):
        for n in NS:
            cnt = Counter(v[3] for (pid, comp), v in bundles.items() if v[4] == st and v[1] == n and comp in ("allP", "oneP"))
            if len(cnt) != n or max(cnt.values()) - min(cnt.values()) > 1:
                errs.append(f"{st} N={n}: 결정적인 자리가 고르지 않음 {dict(cnt)}")
    D = Counter((r["qform"], r["pol_pair"], r["answer"]) for r in R["main"])
    pairs = defaultdict(set)
    for (qf, pid, ans) in D:
        pairs[(qf, pid)].add(ans)
    if any(v != {"Yes", "No"} for v in pairs.values()):
        errs.append("본 칸에서 Yes/No 가 한 쌍을 이루지 않는 최소 쌍이 있음")
    print(f"seed {S}: 본 칸 {len(R['main']):,}문항, 점검용 {len(R['extreme']):,}문항, 최소 쌍 {len(by_pair):,}개, 사진 {man['n_images']:,}장 "
          f"(한 번만 쓰인 사진 {man['images_used_once']:,}장, 최대 {man['max_uses_per_image']}번)")
    return errs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["pools", "build", "check"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--meta", default="data/openimages/meta")
    ap.add_argument("--out", default="data/openimages")
    ap.add_argument("--coco_ann", default="annotations")
    a = ap.parse_args(argv)
    if a.cmd == "pools":
        pools(a.meta, a.out, a.coco_ann)
        return
    bad = 0
    for S in a.seeds:
        if a.cmd == "build":
            man = build(S, a.out)
            print(json.dumps({k: man[k] for k in ("seed", "n_pairs", "n_bundles", "n_images", "max_uses_per_image")}
                             | {n: f["n_records"] for n, f in man["files"].items()}, ensure_ascii=False))
        else:
            errs = check(S, a.out)
            print("\n".join(errs[:30]) if errs else "CHECK_OK")
            bad += len(errs)
    if a.cmd == "build":
        imgs = sorted({l for S in a.seeds for l in (Path(a.out) / f"images_s{S}.txt").read_text().split()})
        (Path(a.out) / "images_all.txt").write_text("\n".join(imgs) + "\n")
        print(f"seed {a.seeds} 를 합친 서로 다른 사진 {len(imgs):,}장 -> {a.out}/images_all.txt")
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
