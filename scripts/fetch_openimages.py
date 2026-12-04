"""Open Images V7 Test 사진 받기 (docs/openimages_check.md). 사용자 승인 뒤에만 돌린다.

    python scripts/fetch_openimages.py [--list data/openimages/images_all.txt] [--root .] [--workers 16]
    python scripts/fetch_openimages.py --verify_only          # 받은 파일만 확인

- 출처: Open Images 의 공개 저장소 (https://s3.amazonaws.com/open-images-dataset/test/<id>.jpg, 긴 변 1,024 픽셀 판, CC BY 2.0).
- 받은 파일마다 크기와 sha256 을 data/openimages/download_manifest.csv 에 적는다. 열리지 않는 파일과 받지 못한 파일을 보고한다.
- 받은 사진끼리의 dHash (64비트) 를 계산해 같은 사진이 있는지 보고한다. --coco_dir 을 주면 그 폴더의 COCO 사진과도 비교한다.
- 사진이 하나라도 없으면 종료 코드 1 (문항을 다시 만들지, 그 쌍을 뺄지는 추론 전에 정한다).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

URL = "https://s3.amazonaws.com/open-images-dataset/test/{id}.jpg"


def dhash(path) -> int | None:
    from PIL import Image
    try:
        with Image.open(path) as im:
            g = im.convert("L").resize((9, 8))
            px = list(g.getdata())
    except Exception:
        return None
    bits = 0
    for r in range(8):
        for c in range(8):
            bits = (bits << 1) | (px[r * 9 + c] > px[r * 9 + c + 1])
    return bits


def fetch(rel: str, root: Path, verify_only: bool) -> dict:
    p = root / rel
    iid = Path(rel).stem
    err = ""
    if not p.exists() and not verify_only:
        p.parent.mkdir(parents=True, exist_ok=True)
        try:
            req = urllib.request.Request(URL.format(id=iid), headers={"User-Agent": "python-urllib"})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            tmp = p.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.rename(p)
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
    if not p.exists():
        return dict(image_id=iid, path=rel, bytes=0, sha256="", dhash="", ok=0, error=err or "없음")
    b = p.read_bytes()
    h = dhash(p)
    return dict(image_id=iid, path=rel, bytes=len(b), sha256=hashlib.sha256(b).hexdigest(), dhash="" if h is None else f"{h:016x}",
                ok=int(h is not None), error="" if h is not None else "열리지 않음")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", default="data/openimages/images_all.txt")
    ap.add_argument("--root", default=".")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--verify_only", action="store_true")
    ap.add_argument("--coco_dir", nargs="*", default=[])
    ap.add_argument("--manifest", default="data/openimages/download_manifest.csv")
    a = ap.parse_args(argv)
    rels = [l.strip() for l in open(a.list) if l.strip()]
    root = Path(a.root)
    with ThreadPoolExecutor(a.workers) as ex:
        rows = list(ex.map(lambda r: fetch(r, root, a.verify_only), rels))
    with open(a.manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    bad = [r for r in rows if not r["ok"]]
    total = sum(r["bytes"] for r in rows)
    print(f"사진 {len(rows):,}장 중 정상 {len(rows) - len(bad):,}장, 문제 {len(bad)}장, 합 {total / 1e9:.2f} GB -> {a.manifest}")
    for r in bad[:20]:
        print("  문제:", r["image_id"], r["error"])
    seen: dict[str, str] = {}
    dup = []
    for r in rows:
        if r["dhash"]:
            if r["dhash"] in seen:
                dup.append((seen[r["dhash"]], r["image_id"]))
            seen.setdefault(r["dhash"], r["image_id"])
    print(f"받은 사진끼리 dHash 가 같은 쌍: {len(dup)}개", dup[:10])
    for d in a.coco_dir:
        files = sorted(Path(d).glob("*.jpg"))
        hit = [(seen[f"{h:016x}"], f.name) for f in files if (h := dhash(f)) is not None and f"{h:016x}" in seen]
        print(f"{d} 의 COCO 사진 {len(files):,}장과 dHash 가 같은 쌍: {len(hit)}개", hit[:10])
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
