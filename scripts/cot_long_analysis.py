"""일반 단계별 추론 재실행 (실험 B) 의 분석과 판정 (docs/final_verification.md 3절, P116–P120). CPU, 레포 루트에서:

    python scripts/cot_long_analysis.py --long results/cot_long/raw/cotlong_s1_test_Z512_qwen7b.csv [--nb 2000]

비교: 바닐라 D (기존 결과), 기존 Z 128토큰 (기존 원자료를 같은 규약으로), 새 Z (--long). 같은 800문항 (COCO test seed 1, ∀).
자연 완료 (모델이 "Final answer:" 와 Yes/No 를 씀) 와 붙여 읽음 (평가 코드가 "Final answer:" 를 붙임) 을 섞지 않는다.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.bench_mih import auc  # noqa: E402

NS = (2, 4, 6, 8)
M1_BASELINE = "results/coco2017_custom/raw/m1/coco2017_s1_m1_agg_test_qwen7b.csv"


def load(path: str, kind: str) -> pd.DataFrame:
    d = pd.read_csv(path).drop_duplicates("qid").set_index("qid")
    d = d[d.qtype.str.startswith("forall")].copy()
    d["yes"] = d.answer == "Yes"
    if kind == "D":
        d["case"], d["gen_answer"], d["cut"] = "자연 완료", np.where(d.m > 0, "Yes", "No"), False
    elif "case" not in d:           # 기존 src.cot_eval 원자료
        d["case"] = np.where(d.format_fail == 1, "붙여 읽음", np.where(d.gen_answer.isna(), "답 없음", "자연 완료"))
        d["cut"] = d.n_gen_tokens >= 128
    else:
        d["cut"] = d.finish_reason == "length"
    d["correct"] = (d.gen_answer == d.answer) & (d.case == "자연 완료")     # 답을 내지 못한 문항은 오답
    return d


def gamma_of(d: pd.DataFrame) -> tuple[float, int]:
    P = d.pivot_table(index=["pair_id", "N"], columns="yes", values="m").dropna()
    if P.empty or not {True, False} <= set(P.columns):
        return float("nan"), 0
    dl = (P[True] - P[False]).reset_index(name="delta")
    if set(dl.N) != set(NS):
        return float("nan"), len(dl)
    mu = np.array([dl[dl.N == n].delta.mean() for n in NS])
    return (float("nan") if (mu <= 0).any() else float(-np.polyfit(np.log(NS), np.log(mu), 1)[0])), len(dl)


def boot(fn, n: int, nb: int, rng) -> tuple[float, float]:
    bs = np.array([fn(rng.integers(0, n, n)) for _ in range(nb)], float)
    bs = bs[~np.isnan(bs)]
    return (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))) if len(bs) > 0.9 * nb else (float("nan"),) * 2


def summarize(d: pd.DataFrame, name: str, nb: int, rng, say) -> None:
    nat, forced = d[d.case == "자연 완료"], d[d.case == "붙여 읽음"]
    say(f"\n--- {name}: 문항 {len(d)}, 자연 완료 {len(nat)} ({len(nat) / len(d):.1%}), 답 없음 {int((d.case == '답 없음').sum())}, 붙여 읽음 {len(forced)}, 절단 {int(d.cut.sum())} ({d.cut.mean():.1%})")
    rows = []
    for n in [*NS, 0]:
        g = d[d.N == n] if n else d
        gn = g[g.case == "자연 완료"]
        gy, gno = gn[gn.yes], gn[~gn.yes]
        y = g.correct.to_numpy(float)
        lo, hi = boot(lambda s: y[s].mean(), len(y), nb, rng)
        rows.append({"N": n or "전체", "문항": len(g), "자연 완료": f"{len(gn)} ({len(gn) / len(g):.0%})", "절단": int(g.cut.sum()),
                     "전체 문항 정확도 [95% CI]": f"{y.mean():.3f} [{lo:.3f}, {hi:.3f}]",
                     "자연 완료 문항의 정확도": f"{(gn.gen_answer == gn.answer).mean():.3f}" if len(gn) else "—",
                     "거짓 Yes (정답 No, n)": f"{(gno.gen_answer == 'Yes').mean():.3f} ({len(gno)})" if len(gno) else "—",
                     "거짓 No (정답 Yes, n)": f"{(gy.gen_answer == 'No').mean():.3f} ({len(gy)})" if len(gy) else "—",
                     "AUC 자연 완료": f"{auc(gn.m, gn.yes):.3f}" if gn.yes.nunique() == 2 and len(gn) >= 20 else "—",
                     "AUC 붙여 읽음": f"{auc(g[g.case == '붙여 읽음'].m, g[g.case == '붙여 읽음'].yes):.3f}"
                     if (g.case == "붙여 읽음").sum() >= 20 and g[g.case == "붙여 읽음"].yes.nunique() == 2 else "—"})
    say(pd.DataFrame(rows).to_string(index=False))
    for label, x in (("자연 완료", nat), ("붙여 읽음", forced)):
        g, k = gamma_of(x)
        say(f"γ ({label}, 양쪽이 모두 {label}인 최소 쌍 {k}/400): {'—' if np.isnan(g) else f'{g:.2f}'}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--long", required=True, help="새 Z 결과 (src.cot_long)")
    ap.add_argument("--z128", default="results/cot/raw/cot_s1_test_Z_qwen7b.csv")
    ap.add_argument("--direct", default="results/coco2017_custom/raw/vanilla/coco2017_s1_e1_test_qwen7b.csv")
    ap.add_argument("--out", default=os.environ.get("OUT", "results/cot_long/analysis"))
    ap.add_argument("--nb", type=int, default=2000)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(0)
    pd.set_option("display.width", 300)
    L: list[str] = []

    def say(*x):
        s = " ".join(str(v) for v in x)
        print(s)
        L.append(s)

    Z = load(a.long, "long")
    D0 = load(a.direct, "D").loc[Z.index]
    Z0 = load(a.z128, "z128").reindex(Z.index)
    say(f"실험 B: 일반 단계별 추론, 생성 상한 {int(Z.max_new_tokens.iloc[0]) if 'max_new_tokens' in Z else '128 (기존)'}. 문항 {len(Z)} (∀).")
    if "repetition_penalty" in Z:
        say(f"생성 설정: 반복 벌점 {Z.repetition_penalty.iloc[0]}, 종료 사유 {Z.finish_reason.value_counts().to_dict()}, 생성 토큰 평균 {Z.n_gen_tokens.mean():.0f} (N별 중앙값 "
            f"{ {int(n): int(g.n_gen_tokens.median()) for n, g in Z.groupby('N')} })")
    if "sec_gen" in Z:
        say(f"비용: 생성한 문항 {len(Z)}개 | 자기회귀 디코딩 걸음 (생성 토큰) 합 {int(Z.n_gen_tokens.sum()):,}개 (문항당 평균 {Z.n_gen_tokens.mean():.0f}, N별 평균 "
            f"{ {int(n): int(g.n_gen_tokens.mean()) for n, g in Z.groupby('N')} }) | 프롬프트 처리 forward {len(Z)}회 + 점수 읽기 forward {len(Z)}회 | "
            f"생성 시간 {Z.sec_gen.sum() / 3600:.2f} GPU시간, 점수 읽기 {Z.sec_read.sum() / 3600:.2f} GPU시간 (토큰당 {Z.sec_gen.sum() / max(Z.n_gen_tokens.sum(), 1):.3f}초)")
    summarize(D0, "바닐라 D (logit 기반 판정)", a.nb, rng, say)
    summarize(Z0, "기존 Z (128토큰)", a.nb, rng, say)
    summarize(Z, "새 Z", a.nb, rng, say)

    ok = lambda b: "성공" if b else "실패"  # noqa: E731
    nat = Z.case == "자연 완료"
    rate, rate_n = nat.mean(), {n: nat[Z.N == n].mean() for n in NS}
    say("\n######## 사전 예측 판정")
    say(f"P116 자연 완료율 전체 {rate:.1%} (기준 95%), N=8 {rate_n[8]:.1%} (기준 90%) ->", ok(rate >= .95 and rate_n[8] >= .90))
    zc, dc = Z.correct.to_numpy(float), D0.correct.to_numpy(float)
    lo, hi = boot(lambda s: zc[s].mean() - dc[s].mean(), len(zc), a.nb, rng)
    say(f"P117 전체 문항 정확도 Z {zc.mean():.3f} 대 D {dc.mean():.3f}, 차이 {zc.mean() - dc.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] ->",
        "판정 불가 (자연 완료율 80% 미만)" if rate < .8 else ok(lo > 0))
    z2, z8 = Z[nat & (Z.N == 2)], Z[nat & (Z.N == 8)]
    if rate_n[2] < .8 or rate_n[8] < .8:
        say("P118 판정 불가 (N=2 또는 N=8 의 자연 완료율 80% 미만)")
    else:
        a2, a8 = (z2.gen_answer == z2.answer).to_numpy(float), (z8.gen_answer == z8.answer).to_numpy(float)
        bs = np.array([rng.choice(a2, len(a2)).mean() - rng.choice(a8, len(a8)).mean() for _ in range(a.nb)])
        d_auc = auc(z2.m, z2.yes) - auc(z8.m, z8.yes)
        say(f"P118 자연 완료 문항의 정확도 N=2 {a2.mean():.3f} − N=8 {a8.mean():.3f} = {a2.mean() - a8.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}] (기준 ≥ .08, CI 하한 > 0), "
            f"AUC 하락 {d_auc:+.3f} (기준 ≥ .05) ->", ok(a2.mean() - a8.mean() >= .08 and np.percentile(bs, 2.5) > 0 and d_auc >= .05))
        near = abs(a2.mean() - a8.mean()) <= .05 and auc(Z[nat].m, Z[nat].yes) >= .93
        say(f"  희석이 크게 줄었는가 (N=8 정확도가 N=2 와 5%p 이내이고 ∀ AUC ≥ .93): {'예 -> 주장을 즉답의 암묵적 집계로 좁힌다' if near else '아니오'}")
    if rate_n[8] < .8 or not os.path.exists(M1_BASELINE):
        say("P119 판정 불가 (N=8 의 자연 완료율 80% 미만이거나 사진별 분해 결과 없음)")
    else:
        # 2026-12-04 사용자 지시: N=8 의 CoT 를 같은 N=8 문항의 사진별 분해 기준선과 비교한다 (전체 N 의 .989 와 비교하지 않는다)
        zn = Z[nat & (Z.N == 8)]
        B = pd.read_csv(M1_BASELINE).drop_duplicates("qid").set_index("qid").reindex(zn.index)
        zm, bm, y = zn.m.to_numpy(), B.m.to_numpy(float), zn.yes.to_numpy()
        pt = auc(zm, y) - auc(bm, y)
        lo, hi = boot(lambda s: auc(zm[s], y[s]) - auc(bm[s], y[s]) if y[s].min() != y[s].max() else np.nan, len(y), a.nb, rng)
        acc8 = Z[Z.N == 8].correct.mean()
        say(f"P119 N=8 전체 문항 정확도 Z {acc8:.3f} 대 D {D0[D0.N == 8].correct.mean():.3f}, N=8 자연 완료 {len(zn)}문항의 AUC Z {auc(zm, y):.3f} − 같은 문항의 사진별 분해 기준선 {auc(bm, y):.3f} = {pt:+.3f} [{lo:+.3f}, {hi:+.3f}] ->",
            ok(acc8 > D0[D0.N == 8].correct.mean() and hi < -.05))
    gy, gno = z8[z8.yes], z8[~z8.yes]
    if len(gy) < 50 or len(gno) < 50:
        say(f"P120 판정 불가 (N=8 의 자연 완료 문항이 정답별 50개 미만: Yes {len(gy)}, No {len(gno)})")
    else:
        fn, fy = (gy.gen_answer == "No").mean(), (gno.gen_answer == "Yes").mean()
        say(f"P120 N=8 자연 완료 문항: 거짓 No {fn:.3f} 대 거짓 Yes {fy:.3f} ->", ok(fn > fy))
    Path(a.out, "report.txt").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
