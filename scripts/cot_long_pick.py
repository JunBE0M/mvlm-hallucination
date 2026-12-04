"""실험 B 의 생성 상한 고르기 (docs/final_verification.md 3절의 규칙, 본 평가 전에 고정). 개발 표본을 상한 1,024 로 돌린 결과를 읽는다.

    python scripts/cot_long_pick.py --dev results/cot_long/raw/cotlong_s1_val_dev_Z1024_qwen7b.csv --out results/cot_long/cap.json

규칙 (2026-12-04 사용자 지시로 고침: 두 상한 모두에 전체 95% 와 N=8 90% 를 함께 본다)
      512토큰 안에 자연 완료된 문항이 전체의 95% 이상이고 N=8 에서 90% 이상이면 512.
      아니면, 1,024 에서 전체 95% 이상이고 N=8 에서 90% 이상이면 1,024.
      둘 다 아니면 고르지 않고 종료 코드 1 (본 평가를 시작하지 않고 보고한다).
비용: 개발 표본의 문항당 시간으로 본 평가 (N 마다 200문항) 의 GPU시간을 추정한다. --max_hours 를 넘으면 종료 코드 2 (본 평가 전에 보고한다).
탐욕적 생성은 상한과 무관하게 같은 글을 쓰므로, 상한 1,024 실행에서 생성 토큰 수가 512 이하인 자연 완료 문항은 상한 512 에서도 자연 완료된다.
점수와 정답 여부는 보지 않는다 (완료 여부와 토큰 수만 쓴다).
"""
from __future__ import annotations

import argparse
import json
import sys

import pandas as pd


def pick(d: pd.DataFrame) -> dict:
    nat = d.case == "자연 완료"
    in512 = nat & (d.n_gen_tokens <= 512)
    r = dict(n=len(d), rate_512=float(in512.mean()), rate_512_N8=float(in512[d.N == 8].mean()), rate_1024=float(nat.mean()),
             rate_1024_N8=float(nat[d.N == 8].mean()), tokens_median_by_N={int(n): float(g.n_gen_tokens.median()) for n, g in d.groupby("N")},
             tokens_max=int(d.n_gen_tokens.max()))
    if r["rate_512"] >= .95 and r["rate_512_N8"] >= .90:
        r["cap"] = 512
    elif r["rate_1024"] >= .95 and r["rate_1024_N8"] >= .90:
        r["cap"] = 1024
    else:
        r["cap"] = None
    if "sec" in d and r["cap"]:
        # 고른 상한에서의 문항당 시간: 상한 1,024 실행의 시간을 토큰 수 비율로 줄여 잡는다 (512 를 고른 경우 512 를 넘긴 문항은 512 에서 끊긴다)
        per_tok = float((d.sec_gen if "sec_gen" in d else d.sec).sum() / max(d.n_gen_tokens.sum(), 1))
        read = float(d.sec_read.mean()) if "sec_read" in d else 0.0
        tok = d.n_gen_tokens.clip(upper=r["cap"])
        r["sec_per_token"] = per_tok
        r["est_main_hours"] = float(sum((tok[d.N == n].mean() * per_tok + read) * 200 for n in sorted(d.N.unique())) / 3600)
        r["est_main_tokens"] = float(sum(tok[d.N == n].mean() * 200 for n in sorted(d.N.unique())))
    return r


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_hours", type=float, default=3.0, help="본 평가의 추정 GPU시간이 이 값을 넘으면 시작하지 않고 보고한다 (사전 추정 약 1.5)")
    a = ap.parse_args(argv)
    r = pick(pd.read_csv(a.dev).drop_duplicates("qid"))
    json.dump(r, open(a.out, "w"), ensure_ascii=False, indent=1)
    print(json.dumps(r, ensure_ascii=False))
    if r["cap"] is None:
        print("PICK_FAIL: 상한 1,024 에서도 자연 완료율 기준 (전체 95%, N=8 90%) 미달 -> 본 평가를 시작하지 않는다")
        sys.exit(1)
    if r.get("est_main_hours", 0) > a.max_hours:
        print(f"PICK_COST: 본 평가 추정 {r['est_main_hours']:.1f} GPU시간 > {a.max_hours} -> 시작 전에 보고한다")
        sys.exit(2)
    print(f"PICK_OK cap={r['cap']}")


if __name__ == "__main__":
    main()
