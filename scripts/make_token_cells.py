"""토큰 수 통제 준비 (docs/token_control.md). CPU, 레포 루트에서:

    python scripts/make_token_cells.py [--seeds 1 2 3] [--out data/tokctl]

만드는 것
  - configs/tok_k{이름}.yaml : configs/default.yaml 에서 model.max_pixels = model.min_pixels = int(448² × k) 만 바꾼 설정.
    min 과 max 를 같게 두면 작은 사진도 그 픽셀 예산으로 커진다 (smart_resize).
  - <out>/test_s{S}_N{n}.jsonl : test.jsonl 에서 N = n 인 문항만 (src.per_image 에는 N 필터가 없어서 따로 둔다).
  - <out>/cells.json : 칸 목록 (주 실험·보조 실험, N, k, 설정 파일, 픽셀 예산, 결과 파일 이름 규칙).

칸 (docs/token_control.md 1-1, 7절). k = 사진당 픽셀 예산 ÷ 448². k = 1 은 기존 결과를 쓴다.
  주 실험 (판정): (N=2, k=4) (2, 2) (4, 2) (6, 4/3)      보조 실험: (4, 1/2) (6, 1/3) (8, 1/4) (8, 1/2)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import read_jsonl, write_jsonl  # noqa: E402

BASE = 448 * 448
K = {"k4": 4.0, "k2": 2.0, "k133": 4 / 3, "k050": 1 / 2, "k033": 1 / 3, "k025": 1 / 4}
CELLS = [("main", 2, "k4"), ("main", 2, "k2"), ("main", 4, "k2"), ("main", 6, "k133"),
         ("aux", 4, "k050"), ("aux", 6, "k033"), ("aux", 8, "k025"), ("aux", 8, "k050")]
DIAG = {"main": [(2, "k4"), (4, "k2"), (6, "k133"), (8, "k1")],        # 총 시각 토큰 ≈ N=8 표준
        "aux": [(2, "k1"), (4, "k050"), (6, "k033"), (8, "k025")]}      # 총 시각 토큰 ≈ N=2 표준
RAW = "results/tokctl/raw"


def pixels(kname: str) -> int:
    return BASE if kname == "k1" else int(BASE * K[kname])


def write_configs(default: str = "configs/default.yaml") -> dict[str, str]:
    """default.yaml 의 두 줄만 바꾼 설정 파일. 다른 줄은 글자 그대로 둔다."""
    src = Path(default).read_text(encoding="utf-8")
    a, b = "  max_pixels: 200704\n", "  min_pixels: null       # null = processor 기본값\n"
    assert src.count(a) == 1 and src.count(b) == 1, "configs/default.yaml 의 해상도 줄이 예상과 다름"
    out = {}
    for name in K:
        p = pixels(name)
        txt = src.replace(a, f"  max_pixels: {p}\n").replace(
            b, f"  min_pixels: {p}       # 토큰 수 통제 (docs/token_control.md): 448² × {K[name]:.4g}, min = max 로 고정\n")
        path = f"configs/tok_{name}.yaml"
        Path(path).write_text(txt, encoding="utf-8")
        out[name] = path
    return out


def out_name(kind: str, S: int, n: int, kname: str, tag: str) -> str:
    """kind: 'e1' (다중 사진 본 실행) 또는 'm1' (단일 사진)."""
    return f"{RAW}/tok_s{S}_N{n}_{kname}_{kind}_{tag}.csv"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--out", default="data/tokctl")
    a = ap.parse_args(argv)
    cfgs = write_configs()
    o = Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    counts = {}
    for S in a.seeds:
        Q = read_jsonl(f"data/splits/coco2017_seed{S}/test.jsonl")
        for n in sorted({c[1] for c in CELLS}):
            sub = [q for q in Q if q["N"] == n]
            write_jsonl(sub, o / f"test_s{S}_N{n}.jsonl")
            counts[f"s{S}_N{n}"] = dict(questions=len(sub), forall=sum(q["qtype"].startswith("forall") for q in sub),
                                        single_pairs=len({(q["cls"], i) for q in sub for i in q["image_ids"]}))
    cells = [dict(arm=arm, N=n, k=kname, k_value=K[kname], pixels=pixels(kname), config=cfgs[kname],
                  questions=f"{a.out}/test_s{{S}}_N{n}.jsonl", out_e1=out_name("e1", 0, n, kname, "{tag}").replace("_s0_", "_s{S}_"),
                  out_m1=out_name("m1", 0, n, kname, "{tag}").replace("_s0_", "_s{S}_")) for arm, n, kname in CELLS]
    man = dict(doc="docs/token_control.md", base_pixels=BASE, k=K, cells=cells, diagonals=DIAG, counts=counts,
               note="k1 칸은 기존 결과 (results/coco2017_custom/raw/vanilla, raw/m1) 를 쓴다. m1 은 seed 1 만 돌린다.")
    (o / "cells.json").write_text(json.dumps(man, ensure_ascii=False, indent=1))
    print(f"설정 파일 {len(cfgs)}개, 문항 부분집합 {len(counts)}개, 칸 {len(cells)}개")
    for S in a.seeds:
        print(f"seed {S}:", {k.split('_')[1]: (v["questions"], v["single_pairs"]) for k, v in counts.items() if k.startswith(f"s{S}_")},
              "(문항 수, 단일 사진 (클래스, 사진) 수)")


if __name__ == "__main__":
    main()
