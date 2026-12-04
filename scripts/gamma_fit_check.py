"""γ 적합도·통계 안정성 점검 (docs/gamma_fit_check.md, 사후. 판정 기준은 계산 전에 문서에 적음). CPU, 레포 루트에서:

    python scripts/gamma_fit_check.py            # 출력 폴더는 OUT 환경 변수 (기본 results/coco2017_custom/analysis/gamma_check)

입력 (읽기만 함)
  - 바닐라: results/coco2017_custom/raw/vanilla/coco2017_s{S}_e1_test{,_extN}_{tag}.csv (7개 모델 × seed 1–3, 큰 N은 3개 모델)
  - 학생: raw/b/coco2017_s{S}_B_e1_test_{tag}_{both,both_m2mean}.csv
  - 극성 2×2: results/polarity/raw (scripts/polarity_analysis.load_subject)
절 (문서의 번호)
  1 F1·F2·F5·F6 바닐라 seed 합침 / 국소 기울기 / F7 N 하나 빼기 / F4 seed별 γ
  2 F3a 외삽: 예측 점이 관측 CI 안인가 (2-3절)
  3 F8 학생 순서 / F9 극성 판정 (쌍 CI 대 클래스 CI)
  4 seed 이질성 Q 검정과 곡률 CI (2-2·2-4절)
  5 F3b 예측구간 검증 (4-1절)
  6 대안 함수 적합도 비교: 멱함수·지수함수·GAVR 누출 모형·평균 + 상수 (4-2절)
정의
  - Δ = 최소 쌍의 m(forall_yes) − m(forall_no). γ = −(log 평균Δ 대 log N 의 기울기).
  - 쌍 재추출: N 칸 안에서 쌍을 복원 추출. 클래스 재추출: 20개 클래스를 복원 추출하고 뽑힌 클래스의 모든 쌍(seed 합침)을 쓴다.
  - 난수: 1–3절은 default_rng(0) 하나를 순서대로 쓴다 (임시 폴더에서 처음 돌린 순서와 같다). 4절은 새 default_rng(0), 5절 default_rng(5), 6절 default_rng(6).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

R = "results/coco2017_custom/raw"
OUT = os.environ.get("OUT", "results/coco2017_custom/analysis/gamma_check")
NB = int(os.environ.get("NB", 2000))
NS = np.array([2, 4, 6, 8])
NE = np.array([10, 12, 14])
MODELS = {"qwen3b": "Qwen2.5-VL-3B", "qwen7b": "Qwen2.5-VL-7B", "qwen3vl8b": "Qwen3-VL-8B", "internvl8b": "InternVL3-8B",
          "llavaov7b": "LLaVA-OV-7B", "idefics3": "Idefics3-8B", "gemma4": "Gemma 4 12B"}
EXT = ["qwen3b", "qwen7b", "internvl8b"]
POL5 = ["qwen3b", "qwen7b", "qwen3vl8b", "internvl8b", "llavaov7b"]
SEEDS = (1, 2, 3)
LINES: list[str] = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LINES.append(s)


# ------------------------------------------------------------------ 자료와 기본 계산
def pairs(path: str, S: int) -> pd.DataFrame:
    d = pd.read_csv(path).drop_duplicates("qid")
    d = d[d.qtype.isin(["forall_yes", "forall_no"])]
    P = d.pivot_table(index=["pair_id", "cls", "N"], columns="qtype", values="m").dropna().reset_index()
    P["delta"] = P.forall_yes - P.forall_no
    P["seed"] = S
    return P[["seed", "pair_id", "cls", "N", "delta"]]


def gam(mu, Ns) -> float:
    mu = np.asarray(mu, float)
    if (mu <= 0).any():
        return np.nan
    return float(-np.polyfit(np.log(Ns), np.log(mu), 1)[0])


def gam_rows(MU, Ns):
    """MU: (B, len(Ns)) -> γ (B,). 평균 ≤ 0 이면 nan."""
    MU = np.asarray(MU, float)
    x = np.log(Ns) - np.log(Ns).mean()
    out = np.full(len(MU), np.nan)
    ok = (MU > 0).all(1)
    y = np.log(MU[ok])
    out[ok] = -(y - y.mean(1, keepdims=True)) @ x / (x @ x)
    return out


def cell_mean(P, Ns, est="mean"):
    out = []
    for n in Ns:
        v = P.delta.to_numpy()[P.N.to_numpy() == n]
        out.append(v.mean() if est == "mean" else stats.trim_mean(v, 0.1) if est == "trim" else np.median(v))
    return np.array(out)


def class_sums(P, Ns, classes):
    S = np.zeros((len(classes), len(Ns)))
    C = np.zeros((len(classes), len(Ns)))
    ci = {c: i for i, c in enumerate(classes)}
    for (c, n), g in P.groupby(["cls", "N"]):
        if n in Ns:
            j = int(np.flatnonzero(Ns == n)[0])
            S[ci[c], j] += g.delta.sum()
            C[ci[c], j] += len(g)
    return S, C


def class_boot_mu(P, Ns, W, classes):
    S, C = class_sums(P, Ns, classes)
    return (W @ S) / np.maximum(W @ C, 1e-12)


def pair_boot_mu(P, Ns, nb, rng):
    cols = []
    for n in Ns:
        v = P.delta.to_numpy()[P.N.to_numpy() == n]
        cols.append(v[rng.integers(0, len(v), (nb, len(v)))].mean(1))
    return np.stack(cols, 1)


def ci(a):
    a = np.asarray(a)[~np.isnan(a)]
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


def quad_c(MU, Ns):
    x = np.log(Ns) - np.log(Ns).mean()
    X = np.stack([np.ones_like(x), x, x ** 2], 1)
    Y = np.log(np.where(MU > 0, MU, np.nan))
    coef = np.linalg.lstsq(X, np.nan_to_num(Y.T, nan=0.0), rcond=None)[0]
    c = coef[2].copy()
    c[np.isnan(Y).any(1)] = np.nan
    return c


def r2_fit(y, x):
    b = np.polyfit(x, y, 1)
    res = y - np.polyval(b, x)
    return 1 - (res ** 2).sum() / ((y - y.mean()) ** 2).sum(), res


def table(df: pd.DataFrame, nd=3):
    say(df.round(nd).to_string(index=False))


# ------------------------------------------------------------------ 6절: 대안 함수 (log 평균Δ = α + h_θ(N), α 는 가중 평균으로 소거)
POS = np.logspace(-4, 0, 401)
FORMS = {
    "P 멱함수": ("lin", lambda N: -np.log(N)),
    "E 지수함수": ("lin", lambda N: -N.astype(float)),
    "G GAVR (ϱ≤1)": ("grid", (np.concatenate([[0.0], POS]), lambda N, t: -np.log(1 + (N - 1) * t))),
    "G' GAVR (ϱ≥0)": ("grid", (np.concatenate([[0.0], np.logspace(-4, 3, 701)]), lambda N, t: -np.log(1 + (N - 1) * t))),
    "M 평균+상수": ("grid", (np.concatenate([[0.0], np.logspace(-4, 2, 601)]), lambda N, r: np.log(1.0 / N + r))),
}


def fit_form(name, N, y, w):
    """가중 최소제곱. 반환: (예측 함수, 모수 설명)."""
    kind, spec = FORMS[name]
    if kind == "lin":
        h = spec(N)
        W = w / w.sum()
        hb, yb = (W * h).sum(), (W * y).sum()
        b = (W * (h - hb) * (y - yb)).sum() / max((W * (h - hb) ** 2).sum(), 1e-12)
        a = yb - b * hb
        return (lambda M: a + b * spec(M)), float(b)
    grid, hf = spec
    W = w / w.sum()
    H = hf(N[None, :], grid[:, None])                 # (격자, N)
    A = ((y[None, :] - H) * W[None, :]).sum(1)        # 격자마다 α 를 가중 평균으로 소거
    sse = (w[None, :] * (y[None, :] - A[:, None] - H) ** 2).sum(1)
    j = int(np.argmin(sse))
    a, t = float(A[j]), float(grid[j])
    return (lambda M: a + hf(M, t)), t


def form_metrics(N, y, w, NEx=None, yex=None):
    out = {}
    for name in FORMS:
        f, th = fit_form(name, N, y, w)
        rmse_in = float(np.sqrt((w * (f(N) - y) ** 2).sum() / w.sum()))
        loo = []
        for j in range(len(N)):
            k = np.arange(len(N)) != j
            fj, _ = fit_form(name, N[k], y[k], w[k])
            loo.append(w[j] * (fj(N[j:j + 1])[0] - y[j]) ** 2)
        rmse_loo = float(np.sqrt(np.sum(loo) / w.sum()))
        ext = float(np.sqrt(np.mean((f(NEx) - yex) ** 2))) if NEx is not None else np.nan
        out[name] = dict(theta=th, rmse_in=rmse_in, rmse_loo=rmse_loo, rmse_ext=ext)
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    rng = np.random.default_rng(0)
    nb = NB

    data = {t: pd.concat([pairs(f"{R}/vanilla/coco2017_s{S}_e1_test_{t}.csv", S) for S in SEEDS], ignore_index=True) for t in MODELS}
    ext = {t: pd.concat([pairs(f"{R}/vanilla/coco2017_s{S}_e1_test_extN_{t}.csv", S) for S in SEEDS], ignore_index=True) for t in EXT}
    classes = sorted(set().union(*[set(P.cls) for P in data.values()]))
    W = rng.multinomial(len(classes), np.ones(len(classes)) / len(classes), size=nb).astype(float)

    # ---------------- 1절
    rows, loo_rows, seed_rows, local_rows = [], [], [], []
    for t, P in data.items():
        mu = cell_mean(P, NS)
        g = gam(mu, NS)
        r2, res = r2_fit(np.log(mu), np.log(NS))
        r2e, _ = r2_fit(np.log(mu), NS.astype(float))
        mu_p = pair_boot_mu(P, NS, nb, rng)
        mu_c = class_boot_mu(P, NS, W, classes)
        gp, gc = gam_rows(mu_p, NS), gam_rows(mu_c, NS)
        cc = quad_c(mu_c, NS)

        def g24(M):
            return -(np.log(M[:, 1]) - np.log(M[:, 0])) / np.log(2)

        def g48(M):
            return gam_rows(M[:, 1:], NS[1:])
        l24, l48 = g24(mu[None])[0], g48(mu[None])[0]
        dlc = g48(mu_c) - g24(mu_c)
        local_rows.append(dict(model=MODELS[t], g_2_4=l24, g_4_8=l48, diff=l48 - l24, diff_lo=ci(dlc)[0], diff_hi=ci(dlc)[1]))
        rows.append(dict(model=MODELS[t], n_pairs=len(P), gamma=g, pair_lo=ci(gp)[0], pair_hi=ci(gp)[1],
                         class_lo=ci(gc)[0], class_hi=ci(gc)[1], width_ratio=(ci(gc)[1] - ci(gc)[0]) / (ci(gp)[1] - ci(gp)[0]),
                         r2_loglog=r2, r2_semilog=r2e, max_abs_res=float(np.abs(res).max()),
                         quad_c=float(quad_c(mu[None], NS)[0]), c_lo=ci(cc)[0], c_hi=ci(cc)[1],
                         g_trim=gam(cell_mean(P, NS, "trim"), NS), g_median=gam(cell_mean(P, NS, "median"), NS),
                         **{f"neg_N{n}": float((P[P.N == n].delta <= 0).mean()) for n in NS}))
        for drop in NS:
            keep = NS[NS != drop]
            loo_rows.append(dict(model=MODELS[t], drop=int(drop), gamma=gam(cell_mean(P, keep), keep)))
        for S in SEEDS:
            Ps = P[P.seed == S]
            gs = gam_rows(pair_boot_mu(Ps, NS, nb, rng), NS)
            seed_rows.append(dict(model=MODELS[t], seed=S, gamma=gam(cell_mean(Ps, NS), NS), lo=ci(gs)[0], hi=ci(gs)[1]))
    T = pd.DataFrame(rows)
    T.to_csv(f"{OUT}/vanilla_gamma.csv", index=False)
    say("== 1. F1·F2·F5·F6: 바닐라, seed 3개 합침 ==")
    table(T)
    say("\n== 1. 국소 기울기 (2→4 대 4·6·8), 차이의 클래스 CI ==")
    table(pd.DataFrame(local_rows))
    L = pd.DataFrame(loo_rows).pivot(index="model", columns="drop", values="gamma").reindex([MODELS[t] for t in MODELS])
    say("\n== 1. F7: N 하나 빼기 (열 = 뺀 N) ==")
    say(L.round(3).to_string())
    Sd = pd.DataFrame(seed_rows)
    Sd.to_csv(f"{OUT}/seed_gamma.csv", index=False)
    say("\n== 1. F4: seed별 γ (쌍 CI) ==")
    table(Sd)

    # ---------------- 2절: F3a
    say("\n== 2. F3a: 외삽 (예측 점이 관측 CI 안인가) ==")
    ext_rows = []
    for t in EXT:
        P, Pe = data[t], ext[t]
        mu, mue = cell_mean(P, NS), cell_mean(Pe, NE)
        bp = np.polyfit(np.log(NS), np.log(mu), 1)
        be = np.polyfit(NS.astype(float), np.log(mu), 1)
        pred_p, pred_e = np.exp(np.polyval(bp, np.log(NE))), np.exp(np.polyval(be, NE))
        obs_ci = np.array([ci(v) for v in pair_boot_mu(Pe, NE, nb, rng).T])
        muc, muec = class_boot_mu(P, NS, W, classes), class_boot_mu(Pe, NE, W, classes)
        B = np.stack([np.polyfit(np.log(NS), np.log(r), 1) if (r > 0).all() else [np.nan, np.nan] for r in muc])
        predc = np.exp(B[:, [1]] + B[:, [0]] * np.log(NE)[None])
        dlog = np.log(np.where(muec > 0, muec, np.nan)) - np.log(predc)
        g_all = gam(np.concatenate([mu, mue]), np.concatenate([NS, NE]))
        r2p, _ = r2_fit(np.log(np.concatenate([mu, mue])), np.log(np.concatenate([NS, NE])).astype(float))
        r2x, _ = r2_fit(np.log(np.concatenate([mu, mue])), np.concatenate([NS, NE]).astype(float))
        for j, n in enumerate(NE):
            lo, hi = ci(dlog[:, j])
            ext_rows.append(dict(model=MODELS[t], N=int(n), obs=mue[j], obs_lo=obs_ci[j, 0], obs_hi=obs_ci[j, 1],
                                 pred_power=pred_p[j], in_ci_power=bool(obs_ci[j, 0] <= pred_p[j] <= obs_ci[j, 1]),
                                 pred_exp=pred_e[j], in_ci_exp=bool(obs_ci[j, 0] <= pred_e[j] <= obs_ci[j, 1]),
                                 ratio_power=mue[j] / pred_p[j], dlog_lo=lo, dlog_hi=hi))
        say(f"{MODELS[t]}: γ(2–8) {gam(mu, NS):.3f}, γ(2–14) {g_all:.3f}, 7점 R² log-log {r2p:.3f} / semi-log {r2x:.3f}")
    E = pd.DataFrame(ext_rows)
    E.to_csv(f"{OUT}/extrapolation.csv", index=False)
    table(E)
    say(f"멱함수 예측이 관측 CI 안: {int(E.in_ci_power.sum())}/{len(E)}, 지수함수: {int(E.in_ci_exp.sum())}/{len(E)}")

    # ---------------- 3절: F8, F9
    say("\n== 3. F8: γ(b) − γ(M2-Mean), seed별, 클래스 CI ==")
    st_rows = []
    for t in EXT:
        for S in SEEDS:
            Pb = pairs(f"{R}/b/coco2017_s{S}_B_e1_test_{t}_both.csv", S)
            Pm = pairs(f"{R}/b/coco2017_s{S}_B_e1_test_{t}_both_m2mean.csv", S)
            gb, gm = gam(cell_mean(Pb, NS), NS), gam(cell_mean(Pm, NS), NS)
            d = gam_rows(class_boot_mu(Pb, NS, W, classes), NS) - gam_rows(class_boot_mu(Pm, NS, W, classes), NS)
            dp = gam_rows(pair_boot_mu(Pb, NS, nb, rng), NS) - gam_rows(pair_boot_mu(Pm, NS, nb, rng), NS)
            st_rows.append(dict(model=MODELS[t], seed=S, g_b=gb, g_m2mean=gm, diff=gb - gm, class_lo=ci(d)[0], class_hi=ci(d)[1],
                                pair_lo=ci(dp)[0], pair_hi=ci(dp)[1]))
    St = pd.DataFrame(st_rows)
    St.to_csv(f"{OUT}/students.csv", index=False)
    table(St)
    say(f"클래스 CI 상한 < 0: {int((St.class_hi < 0).sum())}/{len(St)}")

    say("\n== 3. F9: 극성 2×2 판정 (쌍 CI 대 클래스 CI) ==")
    import polarity_analysis as PA
    from src.bench_mih import auc
    pol_rows = []
    for t in POL5:
        D = pd.concat([PA.load_subject(S, t, None, "results/polarity/raw", R, False) for S in SEEDS], ignore_index=True)
        for qf, cell in [("all", "All"), ("notall_a", "NotAll"), ("any", "Any"), ("none_a", "None")]:
            c = D[(D.qform == qf) & (D.role == "main")]
            a_n = {n: c[c.N == n].groupby("seed").apply(lambda d: auc(d.m, d.yes), include_groups=False).mean() for n in NS}
            P = PA.pair_delta(c).merge(c[["seed", "pol_pair", "cls"]].drop_duplicates(), on=["seed", "pol_pair"])
            g, lo, hi = PA.gamma_ci(P[["seed", "pol_pair", "N", "delta"]], nb, rng)
            gc = gam_rows(class_boot_mu(P, NS, W, classes), NS)
            clo, chi = ci(gc) if (~np.isnan(gc)).mean() > 0.9 else (np.nan, np.nan)
            pol_rows.append(dict(model=MODELS[t], cell=cell, gamma=g, pair_ci=f"[{lo:.2f}, {hi:.2f}]", class_ci=f"[{clo:.2f}, {chi:.2f}]",
                                 verdict_pair=PA.verdict(lo, hi, a_n[2], a_n[8], g), verdict_class=PA.verdict(clo, chi, a_n[2], a_n[8], g)))
    Po = pd.DataFrame(pol_rows)
    Po.to_csv(f"{OUT}/polarity_verdicts.csv", index=False)
    table(Po)
    say(f"판정이 바뀐 칸: {int((Po.verdict_pair != Po.verdict_class).sum())}/{len(Po)}")

    # ---------------- 4절: seed 이질성 (새 난수, 클래스 가중치를 같은 방식으로 먼저 뽑는다)
    say("\n== 4. 곡률 c 의 클래스 CI (소수 넷째 자리), seed 이질성 Q 검정 ==")
    rng4 = np.random.default_rng(0)
    W4 = rng4.multinomial(len(classes), np.ones(len(classes)) / len(classes), size=nb).astype(float)
    het = []
    for t, P in data.items():
        mu = cell_mean(P, NS)
        cc = quad_c(class_boot_mu(P, NS, W4, classes), NS)
        gs, se = [], []
        for S in SEEDS:
            Ps = P[P.seed == S]
            gs.append(gam(cell_mean(Ps, NS), NS))
            se.append(np.nanstd(gam_rows(pair_boot_mu(Ps, NS, nb, rng4), NS)))
        gs, se = np.array(gs), np.array(se)
        w = 1 / se ** 2
        gbar = (w * gs).sum() / w.sum()
        Q = float((w * (gs - gbar) ** 2).sum())
        tau2 = max(0.0, (Q - 2) / (w.sum() - (w ** 2).sum() / w.sum()))
        het.append(dict(model=MODELS[t], c=float(quad_c(mu[None], NS)[0]), c_lo=np.nanpercentile(cc, 2.5), c_hi=np.nanpercentile(cc, 97.5),
                        seed_min=gs.min(), seed_max=gs.max(), Q=Q, p=float(stats.chi2.sf(Q, 2)), tau=np.sqrt(tau2), se_mean=se.mean()))
    H = pd.DataFrame(het)
    H.to_csv(f"{OUT}/seed_heterogeneity.csv", index=False)
    table(H, 4)

    # ---------------- 5절: F3b 예측구간
    say("\n== 5. F3b: 멱함수 예측구간 (적합 불확실성 + 새 관측의 표집 잡음) ==")
    rng5 = np.random.default_rng(5)
    W5 = rng5.multinomial(len(classes), np.ones(len(classes)) / len(classes), size=nb).astype(float)
    pi_rows = []
    for t in EXT:
        P, Pe = data[t], ext[t]
        mu, mue = cell_mean(P, NS), cell_mean(Pe, NE)
        bp = np.polyfit(np.log(NS), np.log(mu), 1)
        lp = np.polyval(bp, np.log(NE))
        for mode in ("쌍", "클래스"):
            if mode == "쌍":
                MB, MEB = pair_boot_mu(P, NS, nb, rng5), pair_boot_mu(Pe, NE, nb, rng5)
            else:
                MB, MEB = class_boot_mu(P, NS, W5, classes), class_boot_mu(Pe, NE, W5, classes)
            ok = (MB > 0).all(1) & (MEB > 0).all(1)
            B = np.stack([np.polyfit(np.log(NS), np.log(r), 1) for r in MB[ok]])
            lpb = B[:, [1]] + B[:, [0]] * np.log(NE)[None]          # 적합 불확실성
            eps = np.log(MEB[ok]) - np.log(mue)[None]                # 새 관측의 표집 잡음 (중심화)
            draw = lpb + eps
            for j, n in enumerate(NE):
                lo, hi = np.exp(np.percentile(draw[:, j], [2.5, 97.5]))
                pi_rows.append(dict(model=MODELS[t], N=int(n), mode=mode, obs=mue[j], pred=float(np.exp(lp[j])), pi_lo=lo, pi_hi=hi,
                                    inside=bool(lo <= mue[j] <= hi)))
    PI = pd.DataFrame(pi_rows)
    PI.to_csv(f"{OUT}/prediction_interval.csv", index=False)
    table(PI)
    for mode in ("쌍", "클래스"):
        s = PI[PI["mode"] == mode]
        say(f"{mode} 단위: 관측이 예측구간 안 {int(s.inside.sum())}/{len(s)}")

    # ---------------- 6절: 대안 함수
    say("\n== 6. 대안 함수 적합도 (log 평균Δ, 가중치 = 1/쌍 재추출 분산) ==")
    rng6 = np.random.default_rng(6)
    W6 = rng6.multinomial(len(classes), np.ones(len(classes)) / len(classes), size=nb).astype(float)
    alt_rows, win_rows = [], []
    for t, P in data.items():
        mu = cell_mean(P, NS)
        y = np.log(mu)
        w = 1 / np.nanvar(np.log(pair_boot_mu(P, NS, nb, rng6)), axis=0)
        if t in EXT:
            mue = cell_mean(ext[t], NE)
            M = form_metrics(NS, y, w, NE, np.log(mue))
        else:
            M = form_metrics(NS, y, w)
        for name, v in M.items():
            alt_rows.append(dict(model=MODELS[t], form=name, **v))
        # 클래스 재추출: N 하나 빼기 오차가 가장 작은 함수
        MC = class_boot_mu(P, NS, W6, classes)
        wins = {k: 0 for k in FORMS}
        nvalid = 0
        for r in MC:
            if (r <= 0).any():
                continue
            mm = form_metrics(NS, np.log(r), w)
            wins[min(mm, key=lambda k: mm[k]["rmse_loo"])] += 1
            nvalid += 1
        win_rows.append(dict(model=MODELS[t], n=nvalid, **{k: wins[k] / max(nvalid, 1) for k in FORMS}))
    A = pd.DataFrame(alt_rows)
    A.to_csv(f"{OUT}/alt_forms.csv", index=False)
    for key, lab in (("rmse_in", "표본 안 가중 RMSE"), ("rmse_loo", "N 하나 빼기 가중 RMSE"), ("rmse_ext", "큰 N 외삽 RMSE (log 비)")):
        piv = A.pivot(index="model", columns="form", values=key).reindex([MODELS[t] for t in MODELS])[list(FORMS)]
        if key == "rmse_ext":
            piv = piv.loc[[MODELS[t] for t in EXT]]
        say(f"\n-- {lab}")
        say(piv.round(3).to_string())
        say("가장 작은 함수: " + ", ".join(f"{m} {piv.loc[m].idxmin()}" for m in piv.index))
    th = A.pivot(index="model", columns="form", values="theta").reindex([MODELS[t] for t in MODELS])[list(FORMS)]
    say("\n-- 모수 (P: γ, E: b, G·G': ϱ, M: 상수/기울기 비 c/a)")
    say(th.round(4).to_string())
    Wn = pd.DataFrame(win_rows)
    Wn.to_csv(f"{OUT}/alt_forms_wins.csv", index=False)
    say("\n-- 클래스 재추출에서 N 하나 빼기 오차가 가장 작은 비율")
    table(Wn)
    # ---------------- 7절: 극성 칸별 GAVR 누출 모수 ϱ (사후, 서술용)
    say("\n== 7. 극성 2×2 칸별 GAVR 누출 모형 적합 (ϱ ≥ 0, 같은 사진 풀·같은 N) ==")
    rng7 = np.random.default_rng(7)
    W7 = rng7.multinomial(len(classes), np.ones(len(classes)) / len(classes), size=nb).astype(float)
    rho_rows = []
    for t in POL5:
        D = pd.concat([PA.load_subject(S, t, None, "results/polarity/raw", R, False) for S in SEEDS], ignore_index=True)
        for qf, cell in [("all", "All"), ("notall_a", "NotAll"), ("any", "Any"), ("none_a", "None")]:
            c = D[(D.qform == qf) & (D.role == "main")]
            P = PA.pair_delta(c).merge(c[["seed", "pol_pair", "cls"]].drop_duplicates(), on=["seed", "pol_pair"])
            mu = cell_mean(P, NS)
            w = 1 / np.nanvar(np.log(np.clip(pair_boot_mu(P, NS, nb, rng7), 1e-9, None)), axis=0)
            _, rho = fit_form("G' GAVR (ϱ≥0)", NS, np.log(mu), w)
            rb = []
            for r in class_boot_mu(P, NS, W7, classes):
                if (r > 0).all():
                    rb.append(fit_form("G' GAVR (ϱ≥0)", NS, np.log(r), w)[1])
            lo, hi = ci(rb)
            rho_rows.append(dict(model=MODELS[t], cell=cell, rho=rho, class_lo=lo, class_hi=hi))
    Rh = pd.DataFrame(rho_rows)
    Rh.to_csv(f"{OUT}/polarity_rho.csv", index=False)
    say(Rh.pivot(index="model", columns="cell", values="rho").reindex([MODELS[t] for t in POL5])[["All", "NotAll", "Any", "None"]].round(3).to_string())
    say("클래스 CI")
    table(Rh)
    with open(f"{OUT}/report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
