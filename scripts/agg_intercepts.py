"""집계 규칙 회귀의 절편과 임계값 0 의 오류 방향 (사후 분석, 예측 없음. docs/agg_robustness.md 10절). 레포 루트에서:
  python scripts/agg_intercepts.py [out_dir]
All 질문 2,400문항 (분할 3개, 바닐라 직접 답) 에서
  1. m = α_{d,N} + β·A(s) 의 절편 α_{d,N} (d 는 분할) 을 평균 집계와 min 집계로. 분할 3개 평균과 최소 쌍 재추출 CI.
     사양 둘: N 마다 기울기 β_N (본문 식 (6)) 과 공통 기울기 β (결과표 35절 (2)).
  2. 임계값 0 의 거짓 Yes (정답 No 인데 m > 0) 와 거짓 No (정답 Yes 인데 m <= 0) 비율을 N 별로.
자료 읽기, 재추출 가중치는 scripts/agg_robustness.py 의 것을 그대로 부른다. 새 추론 없음.
출력: intercept_alpha.csv, intercept_errors_thr0.csv, intercept_report.txt
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "scripts")
sys.path.insert(0, ".")
import agg_robustness as ar  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else "results/coco2017_custom/analysis/agg_robustness"
NS = (2, 4, 6, 8)
AGG = {"평균": lambda Es: Es.mean(1), "min": lambda Es: Es[:, 0]}
BETA_REF = "results/coco2017_custom/analysis/agg_robustness/followup_beta.csv"
L = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    L.append(s)


def wls(X, y, W):
    """재추출 가중치 W[NB, n] 마다 가중 최소제곱 계수 [NB, p]"""
    out = []
    for b0 in range(0, len(W), 200):
        Wn = W[b0:b0 + 200].astype(float)
        WX = Wn[:, :, None] * X[None]
        A = np.einsum("bni,nj->bij", WX, X)
        c = np.einsum("bni,n->bi", WX, y)
        out.append(np.linalg.solve(A, c[..., None])[..., 0])
    return np.concatenate(out)


def pct(v):
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def main():
    rows, errs, chk = [], [], []
    for tag, name in ar.ALL7.items():
        Q = ar.load_test(tag, False)
        D = ar.prep_test(Q, "forall")
        y = Q[Q.family == "forall"]["m_Vanilla"].to_numpy(float)
        assert len(y) == 2400 and np.isfinite(y).all()
        W = ar.make_W(D, np.random.default_rng(0))
        for rule, f in AGG.items():
            a = np.full(len(y), np.nan)
            for N, ii in D["ii"].items():
                a[ii] = f(D["Es"][N])
            # (가) N 마다 기울기: y = α_{d,N} + β_N a
            for N, ii in D["ii"].items():
                X = np.column_stack([D["G"][N], a[ii]])
                c, *_ = np.linalg.lstsq(X, y[ii], rcond=None)
                B = wls(X, y[ii], W[:, ii])
                lo, hi = pct(B[:, :3].mean(1))
                blo, bhi = pct(B[:, 3])
                rows.append(dict(model=name, rule=rule, spec="N별 기울기", N=N, alpha=c[:3].mean(), lo=lo, hi=hi, a1=c[0], a2=c[1], a3=c[2],
                                 beta=c[3], beta_lo=blo, beta_hi=bhi, A_mean=a[ii].mean(), A_le0=(a[ii] <= 0).mean(), m_mean=y[ii].mean()))
            # (나) 공통 기울기: y = α_{d,N} + β a
            G = np.column_stack([((D["seed"] == S) & (D["N"] == N)).astype(float) for N in NS for S in ar.SEEDS])
            X = np.column_stack([G, a])
            c, *_ = np.linalg.lstsq(X, y, rcond=None)
            chk.append(dict(model=name, tag=tag, rule=rule, r2=ar.r2(y, X @ c), beta=c[-1]))
            B = wls(X, y, W)
            blo, bhi = pct(B[:, -1])
            for k, N in enumerate(NS):
                sl, ii = slice(3 * k, 3 * k + 3), D["ii"][N]
                lo, hi = pct(B[:, sl].mean(1))
                rows.append(dict(model=name, rule=rule, spec="공통 기울기", N=N, alpha=c[sl].mean(), lo=lo, hi=hi, a1=c[sl][0], a2=c[sl][1], a3=c[sl][2],
                                 beta=c[-1], beta_lo=blo, beta_hi=bhi, A_mean=a[ii].mean(), A_le0=(a[ii] <= 0).mean(), m_mean=y[ii].mean()))
        # 임계값 0 의 오류 (직접 답)
        yes = D["yes"]
        for N, ii in D["ii"].items():
            fy_i, fn_i = ((~yes[ii]) & (y[ii] > 0)).astype(float), (yes[ii] & (y[ii] <= 0)).astype(float)
            no_i, yes_i, sd = (~yes[ii]).astype(float), yes[ii].astype(float), D["seed"][ii]
            Wn = W[:, ii].astype(float)
            fy_lo, fy_hi = pct((Wn @ fy_i) / (Wn @ no_i))
            fn_lo, fn_hi = pct((Wn @ fn_i) / (Wn @ yes_i))
            per = [(fy_i[sd == S].sum() / no_i[sd == S].sum(), fn_i[sd == S].sum() / yes_i[sd == S].sum()) for S in ar.SEEDS]
            errs.append(dict(model=name, N=N, n_yes=int(yes_i.sum()), n_no=int(no_i.sum()),
                             false_yes=np.mean([p[0] for p in per]), fy_lo=fy_lo, fy_hi=fy_hi,
                             false_no=np.mean([p[1] for p in per]), fn_lo=fn_lo, fn_hi=fn_hi,
                             fy_s1=per[0][0], fy_s2=per[1][0], fy_s3=per[2][0], fn_s1=per[0][1], fn_s2=per[1][1], fn_s3=per[2][1],
                             acc=((y[ii] > 0) == yes[ii]).mean()))

    A, E, C = pd.DataFrame(rows), pd.DataFrame(errs), pd.DataFrame(chk)
    os.makedirs(OUT, exist_ok=True)
    A.to_csv(f"{OUT}/intercept_alpha.csv", index=False)
    E.to_csv(f"{OUT}/intercept_errors_thr0.csv", index=False)

    say("######## 0. 재현 확인")
    d = max(abs(r.r2 - ar.GATE_TEST[r.tag]["All"][2 if r.rule == "평균" else 1]) for r in C.itertuples())
    say(f"공통 기울기의 표본 안 R² (평균, min) 대 결과표 35절 (2): 최대 차이 {d:.4f} (반올림 0.0005 이내여야 한다)")
    assert d < 6e-4
    if os.path.exists(BETA_REF):
        ref = pd.read_csv(BETA_REF)
        x = A[(A.spec == "N별 기울기") & (A.rule == "평균")].merge(ref[ref.subject == "Vanilla"], on=["model", "N"], suffixes=("", "_ref"))
        d = float((x.beta - x.beta_ref).abs().max())
        say(f"평균 집계의 β_N 대 followup_beta.csv: {len(x)}칸, 최대 차이 {d:.2e}")
        assert len(x) == 28 and d < 1e-9
    say("문항 수 (N 마다 정답 Yes, No):", sorted(set(zip(E.n_yes, E.n_no))))

    cell = lambda r: f"{r.alpha:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}]"
    k = 1
    for spec in ("N별 기울기", "공통 기울기"):
        for rule in AGG:
            x = A[(A.spec == spec) & (A.rule == rule)]
            say(f"\n######## {k}. 절편 α (분할 3개 평균 [95% CI]). {spec}, {rule} 집계. N = 2 | 4 | 6 | 8")
            k += 1
            for name in ar.ALL7.values():
                say(f"{name:14s} " + " | ".join(cell(r) for r in x[x.model == name].itertuples()))
    say("\n######## 5. 기울기와 집계 점수의 분포 (N = 2 / 4 / 6 / 8)")
    for name in ar.ALL7.values():
        for rule in AGG:
            x = A[(A.spec == "N별 기울기") & (A.rule == rule) & (A.model == name)]
            b = A[(A.spec == "공통 기울기") & (A.rule == rule) & (A.model == name)].beta.iloc[0]
            say(f"{name:14s} {rule:3s} β_N " + " / ".join(f"{r.beta:.3f}" for r in x.itertuples()) + f"   공통 β {b:.3f}"
                + "   A 평균 " + " / ".join(f"{r.A_mean:+.2f}" for r in x.itertuples())
                + "   A <= 0 비율 " + " / ".join(f"{r.A_le0:.3f}" for r in x.itertuples()))
    say("\n######## 6. 임계값 0 의 오류, 직접 답 (거짓 Yes [95% CI] / 거짓 No [95% CI]). N = 2 | 4 | 6 | 8")
    for name in ar.ALL7.values():
        x = E[E.model == name]
        say(f"{name:14s} " + " | ".join(f"{r.false_yes:.3f} [{r.fy_lo:.3f}, {r.fy_hi:.3f}] / {r.false_no:.3f} [{r.fn_lo:.3f}, {r.fn_hi:.3f}]" for r in x.itertuples()))
        say(f"{'':14s} 정확도 " + " / ".join(f"{r.acc:.3f}" for r in x.itertuples()))
    open(f"{OUT}/intercept_report.txt", "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
