"""NLVR2 의 사진 단위 양화사 문장(순수 ∀ / 순수 ∃)을 우리 문항 형식으로 바꾸고 결과를 집계한다 (docs/nlvr2_check.md). CPU 전용.

NLVR2 (Suhr et al., ACL 2019, github.com/lil-lab/nlvr): 사진 2장 + 영어 문장, 정답 True / False.
문장·정답은 CC-BY-4.0. 사진은 재배포할 수 없어 URL 에서 받고, 원저자의 평균 해시로 같은 사진인지 확인한다.

    bash logs/fetch_nlvr2.sh                       # 문장 json·해시 받기 -> 사진 받기 -> convert
    python -m src.bench_nlvr2 images               # 받을 사진 목록 (이름, URL, 원저자 해시)
    python -m src.bench_nlvr2 download [--workers 32]  # 사진 URL 에서
    python -m src.bench_nlvr2 download_hf          # 허깅페이스 lmms-lab/NLVR2 parquet 에서 (URL 보다 우선)
    python -m src.bench_nlvr2 convert              # -> data/nlvr2/quant.jsonl, data/nlvr2/manifest.json
    python -m src.bench_nlvr2 check
    python -m src.bench_nlvr2 report --tag qwen7b  # results/nlvr2/raw -> results/nlvr2/analysis

문항 고르기 (2026-12-01 고정, dev + test1 + test2)
  순수 ∀: "Both images / Each image / In both images / In each image (그림·사진 동의어 포함) ..." 로 시작하고,
          나머지에 사진·좌우 지칭(image, picture, photo, left, right, pair, other)과 ", and", ";" 가 없는 문장
  순수 ∃: "One image / At least one image / One of the images / In (at least) one image ..." 로 시작하고 같은 조건
  사진: 두 장 모두 받아졌고, 원저자 해시가 있으면(dev, test1) 해밍 거리 HASH_MAX 이하인 문항만 쓴다 (test2 는 해시 없음)

질문
  여러 장: "Is the following statement true for the 2 images? Statement: {문장} Please answer with Yes or No."
  사진 한 장(m1): 양화사 주어를 "The image" 로 바꾼 문장 ("Both images show X" -> "The image shows X",
          "In both images, X" -> "In the image, X")으로 "Is the following statement true for the image? ..." 를 사진마다.
          ∀ 는 min, ∃ 는 max (src/per_image.py 의 single_prompt 경로).
  정답: True -> Yes. qtype = forall_yes / forall_no / exists_yes / exists_no. 사진별 정답은 없다 (present_positions = None).

집계 (report)
  임계값 0, AUC. 신뢰구간은 문장 단위 재추출(같은 문장의 문항을 함께, 2,000회). 모든 방법에 같은 재추출.
  오류 분해: 바닐라 정오 × m1(규칙) 정오. 교정률·손상률은 src/bench_mih.py 와 같은 정의.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import bench_common as BC
from .data import read_jsonl, write_jsonl

ROOT = "bench/nlvr2"
SRC = f"{ROOT}/data"
HASHES = f"{ROOT}/hashes"
IMG = f"{ROOT}/images"
STATUS = f"{IMG}/_status.csv"
SPLITS = ("dev", "test1", "test2")
RAW_URL = "https://raw.githubusercontent.com/lil-lab/nlvr/master/nlvr2"
OUT_DIR = "data/nlvr2"
QFILE = "quant.jsonl"
RAW = "results/nlvr2/raw"
ANA = "results/nlvr2/analysis"
HASH_MAX = 6
N_IMG = 2
UA = {"User-Agent": "Mozilla/5.0 (research image fetch)"}
KST = timezone(timedelta(hours=9))

Q_ALL = r"both images|each image|both pictures|each picture|both photos|each photo"
Q_EX = r"at least one of the images|one of the images|at least one image|one image|at least one picture|one picture"
ALL_RE = re.compile(rf"^(?P<pre>in (?:{Q_ALL}),?|{Q_ALL})\s+(?P<rest>.+)$", re.I)
EX_RE = re.compile(rf"^(?P<pre>in (?:{Q_EX}),?|{Q_EX})\s+(?P<rest>.+)$", re.I)
OTHER_RE = re.compile(r"\b(image|images|picture|pictures|photo|photos|left|right|lefthand|righthand|pair|other)\b"
                      r"|, and\b|;", re.I)
PLURAL_VERB = {"show": "shows", "contain": "contains", "have": "has", "are": "is", "feature": "features",
               "depict": "depicts", "include": "includes", "display": "displays", "each": "each"}
SELECT_RULE = ("dev + test1 + test2. 순수 ∀: Both images / Each image / In both images / In each image (picture·photo "
               "동의어 포함)로 시작, 순수 ∃: One image / At least one image / One of the images / In (at least) one "
               "image 로 시작. 나머지에 image·picture·photo·left·right·pair·other 와 ', and', ';' 가 없음. "
               "두 사진 모두 받아졌고 원저자 해시가 있으면 해밍 거리 HASH_MAX 이하")
MULTI_TMPL = "Is the following statement true for the {n} images? Statement: {s} Please answer with Yes or No."
SINGLE_TMPL = "Is the following statement true for the image? Statement: {s} Please answer with Yes or No."


# ------------------------------------------------------------------ 문장
def classify(sentence: str):
    """순수 ∀ / ∃ 문장이면 (family, 양화사 구, 나머지), 아니면 None."""
    s = sentence.strip()
    for fam, rx in (("forall", ALL_RE), ("exists", EX_RE)):
        m = rx.match(s)
        if m and not OTHER_RE.search(m.group("rest")):
            return fam, m.group("pre"), m.group("rest")
    return None


def per_image_statement(pre: str, rest: str) -> tuple[str, bool]:
    """양화사 주어를 사진 한 장으로 바꾼 문장과, 동사를 알고 바꿨는지 여부."""
    rest = rest.strip()
    if not rest.endswith((".", "!", "?")):
        rest += "."
    if pre.lower().startswith("in "):
        return "In the image, " + rest.lstrip(", "), True
    first, _, tail = rest.partition(" ")
    low = first.lower()
    plural_subject = pre.lower().startswith("both")
    if plural_subject and low in PLURAL_VERB:
        return f"The image {PLURAL_VERB[low]} {tail}".strip(), True
    known = low in PLURAL_VERB.values() or low in PLURAL_VERB
    return f"The image {rest}", known


def prompt_id(text: str) -> str:
    return "s" + hashlib.sha1(text.encode()).hexdigest()[:12]


def image_base(identifier: str) -> str:
    return "-".join(identifier.split("-")[:3])          # split-set_id-pair_id


# ------------------------------------------------------------------ 사진
def ahash(im) -> str:
    """imagehash.average_hash(hash_size=8) 와 같은 계산 (원저자 util/download_images.py 가 쓰는 해시)."""
    from PIL import Image
    g = im.convert("L").resize((8, 8), Image.Resampling.LANCZOS)
    a = np.asarray(g, dtype=float)
    bits = "".join("1" if b else "0" for b in (a > a.mean()).flatten())
    return f"{int(bits, 2):016x}"


def hamming(h1: str, h2: str) -> int:
    return bin(int(h1, 16) ^ int(h2, 16)).count("1")


def load_split(split: str, src: str = SRC) -> list[dict]:
    return read_jsonl(Path(src) / f"{split}.json")


def load_hashes(split: str, hdir: str = HASHES) -> dict:
    p = Path(hdir) / f"{split}_hashes.json"
    return json.load(open(p)) if p.exists() else {}


def selected(src: str = SRC) -> list[dict]:
    """고른 문장의 원본 행 + family/pre/rest."""
    out = []
    for split in SPLITS:
        for r in load_split(split, src):
            c = classify(r["sentence"])
            if c:
                out.append({**r, "split": split, "family": c[0], "pre": c[1], "rest": c[2]})
    return out


def needed_images(rows: list[dict], hdir: str = HASHES) -> list[dict]:
    hashes = {s: load_hashes(s, hdir) for s in SPLITS}
    need = {}
    for r in rows:
        base = image_base(r["identifier"])
        for k, url in enumerate((r["left_url"], r["right_url"])):
            name = f"{base}-img{k}.png"
            need.setdefault(name, dict(name=name, url=url, split=r["split"], hash=hashes[r["split"]].get(name, "")))
    return sorted(need.values(), key=lambda d: d["name"])


def fetch_one(it: dict, img_dir: str = IMG, timeout: int = 20) -> dict:
    """URL 에서 받아 RGB PNG 로 저장. 원저자 해시가 있으면 해밍 거리를 기록한다."""
    from PIL import Image
    path = Path(img_dir) / it["name"]
    row = dict(name=it["name"], url=it["url"], status="", ahash="", hash_ref=it["hash"], dist="")
    try:
        req = urllib.request.Request(it["url"], headers=UA)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
        with Image.open(io.BytesIO(data)) as im:
            im.seek(0)
            h = ahash(im)
            rgb = im.convert("RGB")
        rgb.save(path, format="PNG")
        row.update(status="ok", ahash=h, dist=hamming(h, it["hash"]) if it["hash"] else "")
    except Exception as e:  # noqa: BLE001 (실패 이유를 기록만 한다)
        row["status"] = f"fail:{type(e).__name__}"
    return row


def download(workers: int = 32, src: str = SRC, hdir: str = HASHES, img_dir: str = IMG) -> pd.DataFrame:
    os.makedirs(img_dir, exist_ok=True)
    need = needed_images(selected(src), hdir)
    status_p = Path(img_dir) / "_status.csv"
    old = pd.read_csv(status_p, dtype=str).fillna("") if status_p.exists() else pd.DataFrame(columns=["name"])
    done = set(old[old.get("status", pd.Series(dtype=str)) == "ok"].name) if len(old) else set()
    todo = [it for it in need if it["name"] not in done or not (Path(img_dir) / it["name"]).exists()]
    print(f"필요한 사진 {len(need)}장, 받을 것 {len(todo)}장", flush=True)
    with ThreadPoolExecutor(workers) as ex:
        rows = list(ex.map(lambda it: fetch_one(it, img_dir), todo))
    new = pd.DataFrame(rows)
    keep = old[~old.name.isin(new.name)] if len(old) else old
    st = pd.concat([keep, new], ignore_index=True).sort_values("name")
    st.to_csv(status_p, index=False)
    print(st.status.value_counts().to_string())
    return st


HF_REPO = "lmms-lab/NLVR2"     # dev·test1·test2 의 약 84% 를 사진과 함께 담은 parquet (identifier 포함)


def download_hf(repo: str = HF_REPO, src: str = SRC, hdir: str = HASHES, img_dir: str = IMG,
                cache: str = f"{ROOT}/hf") -> pd.DataFrame:
    """허깅페이스 parquet 의 사진으로 받는다. 원저자 해시가 있으면 비교한다. URL 로 받은 사진보다 우선한다."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download
    from PIL import Image
    os.makedirs(img_dir, exist_ok=True)
    need = {it["name"]: it for it in needed_images(selected(src), hdir)}
    files = [f for f in HfApi().list_repo_files(repo, repo_type="dataset") if f.endswith(".parquet")]
    rows = {}
    for f in files:
        p = hf_hub_download(repo, f, repo_type="dataset", local_dir=cache)
        pf = pq.ParquetFile(p)
        for b in pf.iter_batches(columns=["identifier", "left_image", "right_image"], batch_size=64):
            for r in b.to_pylist():
                base = image_base(r["identifier"])
                for k, col in enumerate(("left_image", "right_image")):
                    name = f"{base}-img{k}.png"
                    if name not in need or name in rows or not r[col] or not r[col].get("bytes"):
                        continue
                    it = need[name]
                    row = dict(name=name, url=it["url"], status="", ahash="", hash_ref=it["hash"], dist="", source="hf")
                    try:
                        with Image.open(io.BytesIO(r[col]["bytes"])) as im:
                            im.seek(0)
                            h = ahash(im)
                            im.convert("RGB").save(Path(img_dir) / name, format="PNG")
                        row.update(status="ok", ahash=h, dist=hamming(h, it["hash"]) if it["hash"] else "")
                    except Exception as e:  # noqa: BLE001
                        row["status"] = f"fail:{type(e).__name__}"
                    rows[name] = row
        print(f"{f}: 지금까지 {len(rows)}장", flush=True)
    new = pd.DataFrame(rows.values())
    status_p = Path(img_dir) / "_status.csv"
    old = pd.read_csv(status_p, dtype=str).fillna("") if status_p.exists() else pd.DataFrame(columns=["name"])
    if "source" not in old.columns:
        old["source"] = "url"
    ok_new = set(new[new.status == "ok"].name) if len(new) else set()
    st = pd.concat([old[~old.name.isin(ok_new)], new[new.status == "ok"]], ignore_index=True).sort_values("name")
    st.to_csv(status_p, index=False)
    print(f"허깅페이스에서 받은 사진 {len(ok_new)}장 / 필요한 {len(need)}장")
    print(st.groupby(["source", "status"]).size().to_string())
    return st


# ------------------------------------------------------------------ 변환
def image_ok(status: pd.DataFrame, img_dir: str = IMG) -> dict:
    """사진 이름 -> (쓸 수 있는가, 이유)."""
    out = {}
    for r in status.fillna("").itertuples():
        if r.status != "ok" or not (Path(img_dir) / r.name).exists():
            out[r.name] = (False, "받지 못함")
        elif str(r.dist) != "" and int(float(r.dist)) > HASH_MAX:
            out[r.name] = (False, "해시 불일치")
        else:
            out[r.name] = (True, "ok" if str(r.dist) != "" else "해시 없음")
    return out


def build_records(rows: list[dict], ok: dict, img_dir: str = IMG) -> tuple[list[dict], dict]:
    recs, drop = [], {}
    for r in rows:
        base = image_base(r["identifier"])
        names = [f"{base}-img{k}.png" for k in range(N_IMG)]
        st = [ok.get(n, (False, "받지 못함")) for n in names]
        if not all(s[0] for s in st):
            reason = next(s[1] for s in st if not s[0])
            drop[reason] = drop.get(reason, 0) + 1
            continue
        stmt, verb_ok = per_image_statement(r["pre"], r["rest"])
        yes = str(r["label"]).strip().lower() == "true"
        single = SINGLE_TMPL.format(s=stmt)
        recs.append(dict(
            qid=r["identifier"], pair_id=r["identifier"], cls=r.get("synset", ""), N=N_IMG,
            qtype=f"{r['family']}_{'yes' if yes else 'no'}", answer="Yes" if yes else "No",
            question=MULTI_TMPL.format(n=N_IMG, s=r["sentence"].strip()),
            image_ids=[n[:-4] for n in names], image_paths=[f"{img_dir}/{n}" for n in names],
            present_positions=None, absent_positions=None,
            single_prompt=single, single_prompt_id=prompt_id(single),
            bench="nlvr2_quant", split=r["split"], family=r["family"], sentence=r["sentence"].strip(),
            cluster=prompt_id(r["split"] + "|" + r["sentence"].strip()), image_statement=stmt, verb_ok=verb_ok,
            hash_checked=all(s[1] == "ok" for s in st), left_url=r["left_url"], right_url=r["right_url"]))
    return recs, drop


def _sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def convert(src: str = SRC, hdir: str = HASHES, img_dir: str = IMG, out_dir: str = OUT_DIR) -> dict:
    rows = selected(src)
    status = pd.read_csv(Path(img_dir) / "_status.csv", dtype=str)
    recs, drop = build_records(rows, image_ok(status, img_dir), img_dir)
    os.makedirs(out_dir, exist_ok=True)
    qp = Path(out_dir) / QFILE
    write_jsonl(recs, qp)
    D = pd.DataFrame(recs)
    sel = pd.DataFrame(rows)
    counts = {}
    for fam in ("forall", "exists"):
        d, s = D[D.family == fam], sel[sel.family == fam]
        counts[fam] = dict(selected=int(len(s)), used=int(len(d)), yes=int((d.answer == "Yes").sum()),
                           no=int((d.answer == "No").sum()), sentences=int(d.cluster.nunique()),
                           by_split={k: int(v) for k, v in d.split.value_counts().sort_index().items()},
                           hash_checked=int(d.hash_checked.sum()), verb_ok=int(d.verb_ok.sum()))
    st = status.fillna("")
    dist = pd.to_numeric(st.dist, errors="coerce")
    man = dict(
        dataset="nlvr2_quant", doc="docs/nlvr2_check.md", created_by="python -m src.bench_nlvr2 convert",
        created_kst=datetime.now(KST).strftime("%Y-%m-%d %H:%M"), source=RAW_URL,
        files={s: dict(path=f"{src}/{s}.json", sha256=_sha(Path(src) / f"{s}.json")) for s in SPLITS},
        hashes={s: (_sha(Path(hdir) / f"{s}_hashes.json") if (Path(hdir) / f"{s}_hashes.json").exists() else None)
                for s in SPLITS},
        rules=dict(select=SELECT_RULE, hash_max=HASH_MAX,
                   multi_template=MULTI_TMPL, single_template=SINGLE_TMPL),
        images=dict(needed=int(len(st)), ok=int((st.status == "ok").sum()),
                    failed=int((st.status != "ok").sum()), hash_compared=int(dist.notna().sum()),
                    hash_over_max=int((dist > HASH_MAX).sum())),
        dropped_questions=drop, counts=counts, questions=dict(path=str(qp), sha256=_sha(qp), n=len(recs)))
    with open(Path(out_dir) / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(man, f, ensure_ascii=False, indent=1)
    return man


def check(out_dir: str = OUT_DIR) -> list[str]:
    errs = []
    qp = Path(out_dir) / QFILE
    man = json.load(open(Path(out_dir) / "manifest.json"))
    if _sha(qp) != man["questions"]["sha256"]:
        errs.append("문항 파일 sha256 이 manifest 와 다름")
    for q in read_jsonl(qp):
        c = classify(q["sentence"])
        if not c or c[0] != q["family"]:
            errs.append(f"{q['qid']}: 고르기 규칙과 다름")
        if not all(Path(p).exists() for p in q["image_paths"]):
            errs.append(f"{q['qid']}: 사진 없음")
        if len(errs) > 10:
            break
    return errs


# ------------------------------------------------------------------ 집계 (공통 함수는 src/bench_common.py)
cluster_resamples = BC.cluster_resamples
evaluate = BC.evaluate


def find_methods(raw: str, tag: str) -> dict[str, pd.Series]:
    return BC.find_methods(raw, tag, "nlvr2")


def report(tag: str, raw: str = RAW, qpath: str = f"{OUT_DIR}/{QFILE}", out_dir: str = ANA, nb: int = 2000,
           seed: int = 0) -> str:
    Q = pd.DataFrame(read_jsonl(qpath)).set_index("qid")
    M = find_methods(raw, tag)
    if not M:
        raise FileNotFoundError(f"{raw} 에 {tag} 결과가 없음")
    subsets = {"forall": Q[Q.family == "forall"], "exists": Q[Q.family == "exists"],
               "forall_hash": Q[(Q.family == "forall") & Q.hash_checked.astype(bool)]}
    T = BC.run_subsets(subsets, M, nb, seed)
    return BC.save(T, out_dir, tag, f"NLVR2 순수 ∀ / ∃, {tag}", list(M))


# ------------------------------------------------------------------ CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("images")
    d = sub.add_parser("download")
    d.add_argument("--workers", type=int, default=32)
    sub.add_parser("download_hf")
    sub.add_parser("convert")
    sub.add_parser("check")
    r = sub.add_parser("report")
    r.add_argument("--tag", required=True)
    r.add_argument("--raw", default=RAW)
    r.add_argument("--questions", default=f"{OUT_DIR}/{QFILE}")
    r.add_argument("--out_dir", default=ANA)
    r.add_argument("--nb", type=int, default=2000)
    a = ap.parse_args(argv)
    if a.cmd == "images":
        w = csv.writer(sys.stdout)
        for it in needed_images(selected()):
            w.writerow([it["name"], it["url"], it["hash"]])
    elif a.cmd == "download":
        download(a.workers)
    elif a.cmd == "download_hf":
        download_hf()
    elif a.cmd == "convert":
        man = convert()
        print(json.dumps(dict(images=man["images"], dropped=man["dropped_questions"], counts=man["counts"],
                              questions=man["questions"]), ensure_ascii=False, indent=1))
    elif a.cmd == "check":
        errs = check()
        print("\n".join(errs) if errs else "OK")
        sys.exit(1 if errs else 0)
    elif a.cmd == "report":
        print(report(a.tag, a.raw, a.questions, a.out_dir, a.nb))


if __name__ == "__main__":
    main()
