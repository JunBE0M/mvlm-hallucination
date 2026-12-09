"""Open Images 극성 실패의 재분석: 헷갈리는 없음 사진 (docs/oi_evidence_check.md, P135–P142). CPU, 레포 루트에서:
  python scripts/oi_evidence_analysis.py support <out_dir>   # 단일 사진 점수와 문항 파일만 본다. 공동 판단 점수(e1)는 열지 않는다
  OI_EVIDENCE_COMMITTED=1 python scripts/oi_evidence_analysis.py run <out_dir>   # 본 분석 (예측 커밋 뒤에만)

기존 코드는 바꾸지 않고 가져다 쓴다
  scripts/strength_match.py   add_cov, match, stats, boot, balance, common_support, auc, gamma_from, (COCO) pair_table, single_scores, add_outcomes
  scripts/polarity_analysis.py verdict, fit_beta (정규화 β)
  src/agg_analysis.py         r2_with_N_intercept, softmin
분석
  A  층화: B 쌍(Any, None)은 모두 없음 묶음의 사진별 margin 최댓값 h, A 쌍(All, NotAll)은 반례 사진의 margin x 로 모델 × N 안 3분위
  B  증거 강도 매칭: 실험 C 의 L2 (모델 × N 층, 허용 거리 0.5, 1:1)
  C  집계 모형 비교: 묶음 점수 ~ N별 절편 + agg(사진별 점수), agg = max / 평균 / min. OI 대 COCO 같은 12개 클래스
  D  예측 Δ 검증: Any 최소 쌍의 관측 Δ 대 평균 모형·max 모형·적합 β 모형의 예측 Δ (상관, 함의 γ)
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import strength_match as sm  # noqa: E402
from polarity_analysis import fit_beta, verdict  # noqa: E402
from src.agg_analysis import r2_with_N_intercept, softmin  # noqa: E402

TAGS = {"qwen7b": "Qwen2.5-VL-7B", "internvl8b": "InternVL3-8B", "gemma4": "Gemma 4 12B"}
JUDGED = ("qwen7b", "internvl8b")          # OI 에서 Any·None 이 희석된 두 모델. 가설 판정은 이 둘로 한다
CLS12 = ("person", "car", "airplane", "boat", "dog", "horse", "motorcycle", "train", "cat", "laptop", "tv", "bus")
RAW = "results/openimages/raw"
NS = sm.NS
QS = sm.QS
KIND = sm.KIND
NB = sm.NB
MIN_CELL = 30            # 층 × N 칸이 이보다 적으면 그 층의 γ 는 판정에 쓰지 않는다 (실험 C 의 MIN_PAIRS 와 같음)
TRACK = ["docs/oi_evidence_check.md", "scripts/oi_evidence_analysis.py"]
FROZEN = ("## 4. 사전 예측", "## 6. 비용")


# ------------------------------------------------------------------ 자료
def oi_pair_table(S):
    """strength_match.pair_table 과 같은 표를 OI 문항에서 만든다 (사진 번호만, 점수 없음)"""
    Q = pd.DataFrame([json.loads(l) for l in open(f"data/openimages/oi_s{S}_main.jsonl")])
    Q = Q[Q.role == "main"]
    rows = []
    for (st, pp), g in Q.groupby(["set", "pol_pair"]):
        one, ext = ("oneN", "allP") if st == "SA" else ("oneP", "allN")
        a, b = g[g.comp == one].iloc[0], g[g.comp == ext].iloc[0]
        ia, ib = list(a.image_ids), list(b.image_ids)
        diff = [i for i in range(len(ia)) if ia[i] != ib[i]]
        if len(diff) != 1:
            raise ValueError(f"최소 쌍이 아님: {pp} {diff}")
        j = diff[0]
        rows.append(dict(seed=S, kind="A" if st == "SA" else "B", pol_pair=pp, cls=a.cls, N=int(a.N), pos=j,
                         dec_id=ia[j], cnt_id=ib[j], sur_ids=[x for i, x in enumerate(ia) if i != j],
                         qid_one=a.base_qid, qid_ext=b.base_qid))
    return pd.DataFrame(rows)


def oi_single(tag, S):
    s = pd.read_csv(f"{RAW}/oi_s{S}_m1_single_{tag}.csv", dtype={"image_id": str})
    return s.drop_duplicates(["cls", "image_id"]).set_index(["cls", "image_id"])["m"].astype(float)


def add_strata_vars(C, s_of):
    """x: 층화 변수. A 쌍은 반례(없음) 사진의 단일 margin, B 쌍은 모두 없음 묶음의 단일 margin 최댓값.
    E_one, E_ext: 두 묶음의 사진별 단일 margin (자리 순서). 점수가 없는 쌍은 add_cov 가 ok=False 로 둔다"""
    C = C.copy()
    C["x"] = np.where(C.kind == "A", -C.e_dec, -np.minimum(C.e_cnt, C.sur_min))
    E1, E2 = [], []
    for r in C.itertuples():
        if not r.ok:
            E1.append(None)
            E2.append(None)
            continue
        sur = [s_of[(r.cls, i)] for i in r.sur_ids]
        E1.append(np.array(sur[:r.pos] + [s_of[(r.cls, r.dec_id)]] + sur[r.pos:]))
        E2.append(np.array(sur[:r.pos] + [s_of[(r.cls, r.cnt_id)]] + sur[r.pos:]))
    C["E_one"], C["E_ext"] = E1, E2
    return C


def load_oi_cov():
    out = {}
    for tag in TAGS:
        parts = []
        for S in sm.SEEDS:
            s = oi_single(tag, S)
            parts.append(add_strata_vars(sm.add_cov(oi_pair_table(S), s), s))
        out[tag] = pd.concat(parts, ignore_index=True)
    return out


def coco_seeds(tag):
    """COCO 극성 원자료가 있는 seed (Gemma 4 는 seed 1 뿐, openimages_check.md 4절과 같음)"""
    return tuple(S for S in sm.SEEDS if os.path.exists(f"results/polarity/raw/pol_s{S}_main_e1_{tag}.csv"))


def coco12_outcomes(C, tag):
    keep, sm.SEEDS = sm.SEEDS, coco_seeds(tag)
    try:
        return sm.add_outcomes(C, tag)
    finally:
        sm.SEEDS = keep


def load_coco12_cov(tag):
    parts = []
    for S in coco_seeds(tag):
        s = sm.single_scores(tag, S)
        P = sm.pair_table(S)
        P = P[P.cls.isin(CLS12)]
        parts.append(add_strata_vars(sm.add_cov(P, s), s))
    return pd.concat(parts, ignore_index=True)


def oi_outcomes(C, tag):
    """strength_match.add_outcomes 의 OI 판: 네 문형이 모두 oi_s{S}_main_e1_{tag}.csv 에 있다"""
    C = C.copy()
    for q in QS:
        C[f"y_{q}"], C[f"n_{q}"] = np.nan, np.nan
    for S in sm.SEEDS:
        t = pd.read_csv(f"{RAW}/oi_s{S}_main_e1_{tag}.csv").drop_duplicates("qid").set_index("qid")["m"].astype(float)
        for i in C.index[C.seed == S]:
            one, ext = C.qid_one[i], C.qid_ext[i]
            if C.kind[i] == "A":
                C.loc[i, ["y_All", "n_All"]] = t[ext + "__all"], t[one + "__all"]
                C.loc[i, ["y_NotAll", "n_NotAll"]] = t[one + "__notall_a"], t[ext + "__notall_a"]
            else:
                C.loc[i, ["y_Any", "n_Any"]] = t[one + "__any"], t[ext + "__any"]
                C.loc[i, ["y_None", "n_None"]] = t[ext + "__none_a"], t[one + "__none_a"]
    for q in QS:
        if C.loc[C.kind == KIND[q], [f"y_{q}", f"n_{q}"]].isna().any().any():
            raise SystemExit(f"{tag} {q}: 빠진 점수")
    return C


def tertiles(C):
    """모델 × N × 쌍 종류 안에서 x 의 3분위 (1 = x 가 가장 낮음 = 가장 깨끗함)"""
    t = pd.Series(np.nan, index=C.index)
    for _, g in C[C.ok].groupby(["kind", "N"]):
        t.loc[g.index] = pd.qcut(g.x.rank(method="first"), 3, labels=[1, 2, 3]).astype(int)
    return t


# ------------------------------------------------------------------ 지표
def gamma_of(dl, Nv):
    mu = {n: dl[Nv == n].mean() for n in NS}
    return np.nan if any(v <= 0 for v in mu.values()) else sm.gamma_from(mu)


def cell_stats(C, ix, q, rng, nb=NB):
    """쌍 색인 ix 에서 질문 q: AUC(N=2), AUC(N=8), γ, 쌍 재추출 CI (N 안), 클래스 재추출 CI, 판정"""
    sub = C.loc[ix]
    y, n = sub[f"y_{q}"].to_numpy(), sub[f"n_{q}"].to_numpy()
    Nv, cls = sub.N.to_numpy(), sub.cls.to_numpy()
    dl = y - n
    a = {k: sm.auc(y[Nv == k], n[Nv == k]) for k in NS}
    g = gamma_of(dl, Nv)
    by_n = {k: np.flatnonzero(Nv == k) for k in NS}
    bs = []
    for _ in range(nb):
        sel = np.concatenate([rng.choice(v, len(v)) for v in by_n.values()])
        bs.append(gamma_of(dl[sel], Nv[sel]))
    bs = np.array(bs)
    lo, hi = (np.percentile(bs[~np.isnan(bs)], [2.5, 97.5]) if (~np.isnan(bs)).mean() > 0.9 else (np.nan, np.nan))
    classes = np.unique(cls)
    gi = {c: np.flatnonzero(cls == c) for c in classes}
    bc = []
    for _ in range(nb):
        sel = np.concatenate([gi[c] for c in rng.choice(classes, len(classes))])
        if any((Nv[sel] == k).sum() < 3 for k in NS):
            continue
        bc.append(gamma_of(dl[sel], Nv[sel]))
    bc = np.array(bc)
    clo, chi = (np.percentile(bc[~np.isnan(bc)], [2.5, 97.5]) if len(bc) and (~np.isnan(bc)).mean() > 0.9 else (np.nan, np.nan))
    nmin = min(len(v) for v in by_n.values())
    return dict(n_min=nmin, drop=a[2] - a[8], g=g, lo=lo, hi=hi, clo=clo, chi=chi,
                verdict=verdict(lo, hi, a[2], a[8], g) if nmin >= MIN_CELL else "칸 부족", boot=bs, **{f"auc{k}": a[k] for k in NS},
                **{f"dl{k}": dl[Nv == k].mean() for k in NS})


def diff_ci(b1, b2):
    d = b1 - b2
    d = d[~np.isnan(d)]
    return tuple(np.percentile(d, [2.5, 97.5])) if len(d) > 0.9 * len(b1) else (np.nan, np.nan)


def bundle_rows(C, q):
    """질문 q 의 묶음마다: 관측 m (부정 술어는 −m), 사진별 단일 margin 벡터 E, N, 쌍 번호, 정답"""
    sub = C[C.ok & (C.kind == KIND[q])]
    neg = -1.0 if q in ("NotAll", "None") else 1.0
    rows = []
    for i, r in sub.iterrows():
        # A: one = oneN (All 정답 No), ext = allP (All 정답 Yes). B: one = oneP (Any 정답 Yes), ext = allN (Any 정답 No)
        if KIND[q] == "A":
            yb, nb_ = ("E_ext", "E_one") if q == "All" else ("E_one", "E_ext")
        else:
            yb, nb_ = ("E_one", "E_ext") if q == "Any" else ("E_ext", "E_one")
        rows.append(dict(pair=i, N=r.N, ans=1, m=neg * r[f"y_{q}"], E=r[yb]))
        rows.append(dict(pair=i, N=r.N, ans=0, m=neg * r[f"n_{q}"], E=r[nb_]))
    return pd.DataFrame(rows)


def agg_r2(B, rng, nb=NB):
    """R² (N별 절편 + 공통 기울기) 의 max·평균·min 비교, 쌍 단위 재추출 CI"""
    y, N = B.m.to_numpy(), B.N.to_numpy()
    X = {"max": np.array([e.max() for e in B.E]), "mean": np.array([e.mean() for e in B.E]), "min": np.array([e.min() for e in B.E])}
    r2 = {k: r2_with_N_intercept(y, x, N)[0] for k, x in X.items()}
    pairs = B.pair.to_numpy()
    up = np.unique(pairs)
    pos = pd.Series(np.arange(len(B))).groupby(pairs).apply(np.array).to_dict()
    bs = []
    for _ in range(nb):
        sel = np.concatenate([pos[p] for p in rng.choice(up, len(up))])
        rr = {k: r2_with_N_intercept(y[sel], x[sel], N[sel])[0] for k, x in X.items()}
        bs.append((rr["max"] - rr["mean"], rr["mean"] - rr["min"]))
    bs = np.array(bs)
    fb = fit_beta(y, list(B.E), N)
    return dict(r2_max=r2["max"], r2_mean=r2["mean"], r2_min=r2["min"], d_maxmean=r2["max"] - r2["mean"],
                d_maxmean_lo=np.percentile(bs[:, 0], 2.5), d_maxmean_hi=np.percentile(bs[:, 0], 97.5),
                d_meanmin=r2["mean"] - r2["min"], d_meanmin_lo=np.percentile(bs[:, 1], 2.5), d_meanmin_hi=np.percentile(bs[:, 1], 97.5),
                beta_norm=fb["beta_norm"], beta_raw=fb["beta_norm"] / fb["esd"], r2_best=fb["r2_best"])


def pred_delta(C, q, beta_raw):
    """최소 쌍의 예측 Δ: 평균, max, 적합 β 의 softmin (정답 Yes 묶음 − 정답 No 묶음, 부정 술어는 부호를 맞춤)"""
    B = bundle_rows(C, q)
    Y, Nn = B[B.ans == 1].set_index("pair"), B[B.ans == 0].set_index("pair")
    sgn = -1.0 if q in ("NotAll", "None") else 1.0      # 부정 술어: bundle_rows 가 뒤집은 m 을 되돌려 Δ 로, 집계값도 같은 방향으로
    out = pd.DataFrame(dict(N=Y.N, obs=sgn * (Y.m - Nn.m.loc[Y.index])))
    for name, f in (("mean", lambda e: e.mean()), ("max", lambda e: e.max()), ("min", lambda e: e.min()),
                    ("beta", lambda e: softmin(e[None, :], beta_raw)[0])):
        out[name] = [sgn * (f(a) - f(b)) for a, b in zip(Y.E, Nn.E.loc[Y.index])]
    return out


# ------------------------------------------------------------------ support (공동 판단 점수를 보지 않는다)
def support(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    L = []

    def say(*a):
        s = " ".join(str(x) for x in a)
        print(s)
        L.append(s)

    CV = load_oi_cov()
    allc = sm.COV["L2"] + ["d", "x"]
    for tag, C in CV.items():
        ok = C[C.ok]
        say(f"\n################ {TAGS[tag]}: 점수가 모두 있는 쌍 A {int((ok.kind == 'A').sum())} / B {int((ok.kind == 'B').sum())}")
        s0 = sm.smd(C, None, allc)
        for c in allc:
            q = {k: np.percentile(ok[ok.kind == k][c], [5, 50, 95]) for k in "AB"}
            say(f"  {c:8s} A [{q['A'][0]:6.2f}, {q['A'][1]:6.2f}, {q['A'][2]:6.2f}]  B [{q['B'][0]:6.2f}, {q['B'][1]:6.2f}, {q['B'][2]:6.2f}]  SMD {s0[c]:+.2f}")
        say("  x 의 N별 중앙값 A (반례 margin) / B (없음 묶음 최댓값 h): " +
            " | ".join(f"N={n} {ok[(ok.kind == 'A') & (ok.N == n)].x.median():+.2f} / {ok[(ok.kind == 'B') & (ok.N == n)].x.median():+.2f}" for n in NS))
        t = tertiles(C)
        say("  3분위 경계 (B 의 h, N별 1/3·2/3 지점): " + " | ".join(
            f"N={n} {np.percentile(ok[(ok.kind == 'B') & (ok.N == n)].x, 100 / 3):+.2f}, {np.percentile(ok[(ok.kind == 'B') & (ok.N == n)].x, 200 / 3):+.2f}" for n in NS))
        say("  3분위별 쌍 수 (B, N=2/4/6/8): " + " | ".join(
            f"T{k} " + "/".join(str(int(((t == k) & (C.kind == 'B') & (C.N == n)).sum())) for n in NS) for k in (1, 2, 3)))
        say("  깨끗한 층 (B: h < 0 = 없음 사진을 모두 없음으로 읽음, A: x < 0) 쌍 수 N=2/4/6/8: B " +
            "/".join(str(int(((ok.kind == 'B') & (ok.N == n) & (ok.x < 0)).sum())) for n in NS) + " | A " +
            "/".join(str(int(((ok.kind == 'A') & (ok.N == n) & (ok.x < 0)).sum())) for n in NS))
        cs = sm.common_support(C, np.flatnonzero((C.kind == "A") & C.ok), np.flatnonzero((C.kind == "B") & C.ok))
        say("  공통 지지: " + " | ".join(f"{c} {v[2]:.0%}/{v[3]:.0%}" for c, v in cs.items()))
        for name, cal in (("L2", sm.CALIPER), ("L2-엄격", 0.25), ("L2-넓게", 1.0)):
            pr = sm.match(C, sm.COV["L2"], cal, ("N",), "none")
            nN = pd.Series([C.N[a] for a, _ in pr]).value_counts()
            s1 = sm.smd(C, pr, allc)
            hb = C.loc[[b for _, b in pr]]
            say(f"  매칭 {name} (허용 {cal}): N=2/4/6/8 " + "/".join(str(int(nN.get(n, 0))) for n in NS) +
                f", 최대 |SMD| {max(abs(v) for k, v in s1.items() if k != 'x'):.2f} (" + ", ".join(f"{k} {v:+.2f}" for k, v in s1.items()) + ")"
                + f", 매칭된 B 쌍의 h 중앙값 {hb.x.median():+.2f} (전체 B {ok[ok.kind == 'B'].x.median():+.2f}), h < 0 비율 {(hb.x < 0).mean():.0%} (전체 {(ok[ok.kind == 'B'].x < 0).mean():.0%})")
    say("\n################ COCO 같은 12개 클래스 (집계 모형 비교의 대조): 점수가 모두 있는 쌍, B 의 h 중앙값")
    for tag in TAGS:
        C = load_coco12_cov(tag)
        ok = C[C.ok]
        say(f"  {TAGS[tag]:15s} seed {coco_seeds(tag)} A {int((ok.kind == 'A').sum())} / B {int((ok.kind == 'B').sum())}, B 의 h 중앙값 N=2/8 "
            f"{ok[(ok.kind == 'B') & (ok.N == 2)].x.median():+.2f} / {ok[(ok.kind == 'B') & (ok.N == 8)].x.median():+.2f}, h < 0 비율 {(ok[ok.kind == 'B'].x < 0).mean():.0%}")
    open(f"{out_dir}/support_report.txt", "w").write("\n".join(L) + "\n")


# ------------------------------------------------------------------ 본 분석
def verify_commit():
    import subprocess as sp

    def g(*a):
        return sp.run(["git", *a], capture_output=True, text=True)

    for f in TRACK:
        if g("ls-files", "--error-unmatch", f).returncode:
            raise SystemExit(f"git 이 추적하지 않음: {f}")
    if g("diff", "--quiet", "HEAD", "--", *TRACK).returncode:
        raise SystemExit("커밋 뒤에 바뀐 파일이 있음")
    first = g("log", "--diff-filter=A", "--format=%H", "--", TRACK[0]).stdout.split()[-1]

    def part(txt):
        return txt.split(FROZEN[0], 1)[1].split(FROZEN[1], 1)[0]

    same = part(g("show", f"{first}:{TRACK[0]}").stdout) == part(open(TRACK[0]).read())
    remote = g("branch", "-r", "--contains", first).stdout.split()
    return dict(first=first, same=same, remote=" ".join(remote) or "없음 (push 전)")


def run(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    L = []
    rng = np.random.default_rng(1)

    def say(*a):
        s = " ".join(str(x) for x in a)
        print(s)
        L.append(s)

    vc = verify_commit()
    say(f"예측 커밋 {vc['first'][:7]} (원격: {vc['remote']}), 4–5절이 그 커밋과 같음: {vc['same']}")
    if not vc["same"]:
        raise SystemExit("예측 절이 바뀜")
    f3 = lambda r, k="g": f"{r[k]:.2f} [{r['lo']:.2f}, {r['hi']:.2f}]" if pd.notna(r[k]) else "Δ≤0"  # noqa: E731
    CV = load_oi_cov()
    rows, keep = [], {}
    # ---------------- A
    say("\n######## A. 층화 (모델 × N 안 3분위. B 쌍 = 없음 묶음의 단일 margin 최댓값 h, A 쌍 = 반례 사진의 단일 margin)")
    say("칸: AUC N=2 → N=8, γ [쌍 재추출 95% CI] (클래스 재추출 CI), 판정")
    for tag, C0 in CV.items():
        C = oi_outcomes(C0[C0.ok], tag)
        C["t"] = tertiles(C)
        keep[tag] = C
        say(f"-- {TAGS[tag]}")
        for q in QS:
            line = []
            for k in ("전체", 1, 2, 3, "깨끗"):
                side = C.kind == KIND[q]
                ix = C.index[side] if k == "전체" else C.index[side & (C.x < 0)] if k == "깨끗" else C.index[side & (C.t == k)]
                r = cell_stats(C, ix, q, rng)
                rows.append(dict(model=TAGS[tag], tag=tag, q=q, stratum=str(k), **{a: b for a, b in r.items() if a != "boot"}))
                keep[(tag, q, str(k))] = r["boot"]
                line.append(f"{k}: {r['auc2']:.3f}→{r['auc8']:.3f} {f3(r)} ({r['clo']:.2f}, {r['chi']:.2f}) {r['verdict']} [최소 {r['n_min']}]")
            say(f"  {q:6s} " + " | ".join(line))
        for q in QS:
            lo, hi = diff_ci(keep[(tag, q, "3")], keep[(tag, q, "1")])
            g3 = [r for r in rows if r["tag"] == tag and r["q"] == q and r["stratum"] == "3"][0]["g"]
            g1 = [r for r in rows if r["tag"] == tag and r["q"] == q and r["stratum"] == "1"][0]["g"]
            rows.append(dict(model=TAGS[tag], tag=tag, q=q, stratum="T3−T1", g=g3 - g1, lo=lo, hi=hi))
            say(f"  γ(T3) − γ(T1) {q:6s} {g3 - g1:+.2f} [{lo:+.2f}, {hi:+.2f}]")
    A = pd.DataFrame(rows)
    A.to_csv(f"{out_dir}/A_strata.csv", index=False)
    # ---------------- B
    say("\n######## B. 증거 강도 매칭 (실험 C 의 L2: 층 = N, 허용 거리 0.5, 1:1. 회귀 보정 G 가 주 지표)")
    brow, bal = [], []
    for tag, C in ((t, keep[t]) for t in TAGS):
        C = C.reset_index(drop=True)
        V = dict(N=C.N.to_numpy(), d=C.d.to_numpy(), cls=C.cls.to_numpy(), X=C[sm.COV["L2"]].to_numpy())
        for q in QS:
            V[f"dl_{q}"] = (C[f"y_{q}"] - C[f"n_{q}"]).to_numpy()
        FA, FB = np.flatnonzero(C.kind == "A"), np.flatnonzero(C.kind == "B")
        S_ = {"전체": (FA, FB, "side")}
        for name, cal in (("L2", sm.CALIPER), ("L2-엄격", 0.25)):
            pr = np.array(sm.match(C, sm.COV["L2"], cal, ("N",), "none"), dtype=int).reshape(-1, 2)
            S_[name] = (pr[:, 0], pr[:, 1], "unit")
        for name, (ia, ib, mode) in S_.items():
            nN = {n: int((V["N"][ia] == n).sum()) for n in NS}
            r = dict(model=TAGS[tag], tag=tag, sample=name, **{f"n{n}": v for n, v in nN.items()},
                     judgeable=min(nN.values()) >= MIN_CELL and min(int((V["N"][ib] == n).sum()) for n in NS) >= MIN_CELL)
            bal.append(sm.balance(C, ia, ib, FA, FB, TAGS[tag], name))
            if r["judgeable"]:
                adj = name != "전체"
                st = sm.stats(V, ia, ib, adj)
                ci, cc = sm.boot(V, ia, ib, adj, mode), sm.boot(V, ia, ib, adj, "class")
                for k, v in st.items():
                    r[k], (r[k + "_lo"], r[k + "_hi"]), (r[k + "_clo"], r[k + "_chi"]) = v, ci[k], cc[k]
                for q in QS:
                    ix = ia if KIND[q] == "A" else ib
                    cs = cell_stats(C, ix, q, rng)
                    r[f"auc2_{q}"], r[f"auc8_{q}"], r[f"v_{q}"] = cs["auc2"], cs["auc8"], cs["verdict"]
                    r[f"glo_{q}"], r[f"ghi_{q}"] = cs["lo"], cs["hi"]
                r["h_med_B"] = float(np.median(C.x.to_numpy()[ib]))
            brow.append(r)
    Bt, Bal = pd.DataFrame(brow), pd.DataFrame(bal)
    Bt.to_csv(f"{out_dir}/B_matching.csv", index=False)
    Bal.to_csv(f"{out_dir}/B_balance.csv", index=False)
    for _, b in Bal.iterrows():
        say(f"  균형 {b['model']:15s} {b['sample']:6s} " + " ".join(f"SMD {c} {b['smd_' + c]:+.2f}" for c in sm.COV["L2"]) +
            " | 유지율 " + "/".join(f"{b[f'keep_N{n}']:.2f}" for n in NS))
    for _, r in Bt.iterrows():
        if not r.judgeable:
            say(f"  {r.model:15s} {r['sample']:6s} 판정 불가 (쌍 N=2/4/6/8 {r.n2}/{r.n4}/{r.n6}/{r.n8})")
            continue
        g = "G_adj" if r["sample"] != "전체" else "G"
        say(f"  {r.model:15s} {r['sample']:6s} 쌍 {r.n2}/{r.n4}/{r.n6}/{r.n8} | " +
            " ".join(f"{q} {r[f'g_{q}']:.2f} [{r[f'glo_{q}']:.2f}, {r[f'ghi_{q}']:.2f}] {r[f'auc2_{q}']:.3f}→{r[f'auc8_{q}']:.3f} {r[f'v_{q}']}" for q in QS) +
            f" | G1 {r.G1:.2f} [{r.G1_lo:.2f}, {r.G1_hi:.2f}] G2 {r.G2:.2f} [{r.G2_lo:.2f}, {r.G2_hi:.2f}] | {g} {r[g]:.2f} [{r[g + '_lo']:.2f}, {r[g + '_hi']:.2f}] "
            f"(클래스 {r[g + '_clo']:.2f}, {r[g + '_chi']:.2f})" + (f" | 매칭 B 의 h 중앙값 {r.h_med_B:+.2f}" if "h_med_B" in r and pd.notna(r.h_med_B) else ""))
    # ---------------- C
    say("\n######## C. 집계 모형 비교: 묶음 점수 ~ N별 절편 + agg(사진별 단일 margin). R², R²(max) − R²(평균) [쌍 재추출 CI], R²(평균) − R²(min), 정규화 β")
    crow = []
    for tag in TAGS:
        sets = {"OI": keep[tag]}
        Cc = load_coco12_cov(tag)
        sets["COCO12"] = coco12_outcomes(Cc[Cc.ok].reset_index(drop=True), tag)
        for ds, C in sets.items():
            for q in QS:
                r = agg_r2(bundle_rows(C, q), rng)
                crow.append(dict(model=TAGS[tag], tag=tag, data=ds, q=q, **r))
                say(f"  {TAGS[tag]:15s} {ds:6s} {q:6s} R² max {r['r2_max']:.3f} 평균 {r['r2_mean']:.3f} min {r['r2_min']:.3f} | "
                    f"max−평균 {r['d_maxmean']:+.3f} [{r['d_maxmean_lo']:+.3f}, {r['d_maxmean_hi']:+.3f}] | 평균−min {r['d_meanmin']:+.3f} "
                    f"[{r['d_meanmin_lo']:+.3f}, {r['d_meanmin_hi']:+.3f}] | β {r['beta_norm']:+.2f}")
        keep[("coco", tag)] = sets["COCO12"]
    Ct = pd.DataFrame(crow)
    Ct.to_csv(f"{out_dir}/C_aggregation.csv", index=False)
    # ---------------- D
    say("\n######## D. 예측 Δ 검증 (최소 쌍): 관측 Δ 와 예측 Δ 의 상관 r (N 합침), N 안 상관의 평균, 함의 γ (예측 Δ 의 N별 평균으로 적합)")
    drow = []
    for tag in TAGS:
        for ds, C in (("OI", keep[tag]), ("COCO12", keep[("coco", tag)])):
            for q in ("Any", "None", "All", "NotAll"):
                b = Ct[(Ct.tag == tag) & (Ct.data == ds) & (Ct.q == q)].iloc[0].beta_raw
                P = pred_delta(C, q, b)
                go = gamma_of(P.obs.to_numpy(), P.N.to_numpy())
                r = dict(model=TAGS[tag], tag=tag, data=ds, q=q, g_obs=go)
                for k in ("mean", "max", "min", "beta"):
                    r[f"r_{k}"] = np.corrcoef(P.obs, P[k])[0, 1]
                    r[f"rw_{k}"] = np.mean([np.corrcoef(g.obs, g[k])[0, 1] for _, g in P.groupby("N")])
                    r[f"g_{k}"] = gamma_of(P[k].to_numpy(), P.N.to_numpy())
                idx = np.arange(len(P))
                bs = []
                for _ in range(NB):
                    s = rng.choice(idx, len(idx))
                    bs.append(np.corrcoef(P.obs.to_numpy()[s], P["max"].to_numpy()[s])[0, 1] - np.corrcoef(P.obs.to_numpy()[s], P["mean"].to_numpy()[s])[0, 1])
                r["dr_lo"], r["dr_hi"] = np.percentile(bs, [2.5, 97.5])
                drow.append(r)
                say(f"  {TAGS[tag]:15s} {ds:6s} {q:6s} γ 관측 {go:.2f} | 평균 모형 r {r['r_mean']:.2f} (N 안 {r['rw_mean']:.2f}) γ {r['g_mean']:.2f} | "
                    f"max r {r['r_max']:.2f} (N 안 {r['rw_max']:.2f}) γ {r['g_max']:.2f} | 적합 β r {r['r_beta']:.2f} γ {r['g_beta']:.2f} | "
                    f"r(max) − r(평균) [{r['dr_lo']:+.2f}, {r['dr_hi']:+.2f}]")
    Dt = pd.DataFrame(drow)
    Dt.to_csv(f"{out_dir}/D_prediction.csv", index=False)
    judge(A, Bt, Ct, Dt, say)
    figure(A, out_dir)
    open(f"{out_dir}/report.txt", "w").write("\n".join(L) + "\n")


def judge(A, Bt, Ct, Dt, say):
    """docs/oi_evidence_check.md 4–5절의 예측과 가설 판정 (커밋한 기준 그대로)"""
    say("\n######## 사전 예측 판정 (P135–P142)")
    ok = lambda b: "맞음" if b else "틀림"  # noqa: E731
    g = lambda t, q, k, c="g": A[(A.tag == t) & (A.q == q) & (A.stratum == str(k))].iloc[0][c]  # noqa: E731
    nmin = lambda t, q, k: A[(A.tag == t) & (A.q == q) & (A.stratum == str(k))].iloc[0]["n_min"]  # noqa: E731
    L2 = Bt[Bt["sample"] == "L2"].set_index("tag")
    F = Bt[Bt["sample"] == "전체"].set_index("tag")
    c = sum(g(t, q, "T3−T1", "lo") > 0 for t in JUDGED for q in ("Any", "None"))
    say(f"P135 Any·None 의 γ(T3) − γ(T1) CI 하한 > 0 (7B·InternVL3): {c}/4 (기준 3) -> {ok(c >= 3)}")
    c = sum(all(g(t, "All", k, "lo") > 0.5 for k in (1, 2, 3)) for t in JUDGED)
    say(f"P136 All 은 반례 강도 세 층 모두 γ CI 하한 > 0.5 (7B·InternVL3): {c}/2 (기준 2) -> {ok(c == 2)}")
    c = sum(g("qwen7b", q, "깨끗") < 0.5 for q in ("Any", "None"))
    say(f"P137 (확신 낮음) 7B 의 깨끗한 층 (h < 0) 에서 Any·None γ < 0.5: {c}/2 (기준 2) -> {ok(c == 2)}")
    r = L2.loc["qwen7b"]
    p138 = bool(r.judgeable) and r.G_adj > F.loc["qwen7b"].G and r.G_adj_lo > 0
    say(f"P138 7B 의 L2 매칭: G(보정) {r.get('G_adj', np.nan):.2f} > G(전체) {F.loc['qwen7b'].G:.2f} 이고 CI 하한 {r.get('G_adj_lo', np.nan):.2f} > 0 -> {ok(p138)}")
    c1 = int(((Ct.data == "OI") & (Ct.q == "Any") & (Ct.d_maxmean_lo > 0)).sum())
    c2 = int(((Ct.data == "COCO12") & (Ct.q == "Any") & (Ct.d_maxmean_lo > 0)).sum())
    say(f"P139 Any 의 R²(max) > R²(평균) (CI 하한 > 0): OI {c1}/3 (기준 2), COCO12 {c2}/3 (기준 3) -> {ok(c1 >= 2 and c2 == 3)}")
    c1 = int(((Ct.data == "OI") & (Ct.q == "All") & (Ct.d_meanmin_lo > 0)).sum())
    c2 = int(((Ct.data == "COCO12") & (Ct.q == "All") & (Ct.d_meanmin_lo > 0)).sum())
    say(f"P140 All 의 R²(평균) > R²(min) (CI 하한 > 0): OI {c1}/3, COCO12 {c2}/3 (기준 각 2) -> {ok(c1 >= 2 and c2 >= 2)}")
    c = int(((Dt.data == "OI") & (Dt.q == "Any") & (Dt.dr_lo > 0)).sum())
    say(f"P141 OI Any: 관측 Δ 와의 상관이 max 예측 > 평균 예측 (CI 하한 > 0): {c}/3 (기준 2) -> {ok(c >= 2)}")
    d = Dt[Dt.q == "Any"].set_index(["data", "tag"])
    c = sum(abs(d.loc[(ds, t)].g_beta - d.loc[(ds, t)].g_obs) <= 0.2 for ds in ("OI", "COCO12") for t in JUDGED)
    say(f"P142 (확신 낮음) 적합 β 집계의 함의 γ 가 관측 γ 와 0.2 이내 (Any, OI·COCO12 × 7B·InternVL3): {c}/4 (기준 3) -> {ok(c >= 3)}")
    say("\n######## 가설 판정 (5절 표)")
    verdicts = {}
    for t in JUDGED:
        a_h = all(g(t, q, "T3−T1", "lo") > 0 for q in ("Any", "None"))
        clean = []                         # 깨끗한 표본: 절대 층 (h < 0, N마다 30쌍 이상) 과 L2 매칭 (판정 가능할 때)
        if all(nmin(t, q, "깨끗") >= MIN_CELL for q in ("Any", "None")):
            clean.append(("깨끗한 층", {q: (g(t, q, "깨끗"), g(t, q, "깨끗", "lo")) for q in ("Any", "None")}))
        if L2.loc[t].judgeable:
            clean.append(("L2 매칭", {q: (L2.loc[t][f"g_{q}"], L2.loc[t][f"glo_{q}"]) for q in ("Any", "None")}))
        only = not clean
        if only:                           # 깨끗한 표본이 판정 불가면 T1 으로 대신하고 '층화만' 으로 적는다
            clean.append(("T1 (대체)", {q: (g(t, q, 1), g(t, q, 1, "lo")) for q in ("Any", "None")}))
        b_h = all(v[0] < 0.5 for _, s in clean for v in s.values())
        b_g = any(v[1] > 0.5 for _, s in clean for v in s.values())
        v = "H-hardneg" if a_h and b_h else "H-general" if b_g and not a_h else "혼합"
        v += " (층화만)" if only else ""
        verdicts[t] = v
        say(f"  {TAGS[t]:15s} 용량-반응 (T3 > T1, Any·None): {a_h} | 깨끗한 표본 " +
            "; ".join(f"{n}: " + ", ".join(f"{q} γ {x[0]:.2f} (하한 {x[1]:.2f})" for q, x in s.items()) for n, s in clean) + f" -> {v}")
    vs = [v.split(" (")[0] for v in verdicts.values()]
    tot = ("H-hardneg 지지" if all(v == "H-hardneg" for v in vs) else "H-general 지지" if all(v == "H-general" for v in vs)
           else "혼합 (모델마다 갈리거나 두 근거가 엇갈림)")
    say(f"전체: {tot}")


def figure(A, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(TAGS), 4, figsize=(13, 3.0 * len(TAGS)), sharey=True)
    col = {"1": "#2a9d8f", "2": "#e9c46a", "3": "#e76f51", "전체": "#555555"}
    lab = {"1": "T1 (cleanest)", "2": "T2", "3": "T3 (hardest)", "전체": "all"}
    for i, t in enumerate(TAGS):
        for j, q in enumerate(QS):
            ax = axes[i, j]
            for k in ("전체", "1", "2", "3"):
                r = A[(A.tag == t) & (A.q == q) & (A.stratum == k)].iloc[0]
                ax.plot(NS, [r[f"auc{n}"] for n in NS], marker="o", color=col[k], label=lab[k], lw=2 if k != "전체" else 1,
                        ls="--" if k == "전체" else "-", ms=4)
            ax.set_xticks(NS)
            ax.grid(alpha=.3)
            if i == 0:
                ax.set_title(q)
            if j == 0:
                ax.set_ylabel(f"{TAGS[t]}\nAUC")
            if i == len(TAGS) - 1:
                ax.set_xlabel("N (images)")
    axes[0, 0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Open Images: AUC vs N by single-image evidence tertile (B: max absent-image margin; A: counterexample margin)", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/strata_auc_vs_N.png", dpi=150)


if __name__ == "__main__":
    cmd, out = sys.argv[1], sys.argv[2]
    if cmd == "support":
        support(out)
    elif cmd == "run":
        if os.environ.get("OI_EVIDENCE_COMMITTED") != "1":
            raise SystemExit("본 분석은 예측을 커밋한 뒤에만 돌린다. 확인했으면 OI_EVIDENCE_COMMITTED=1 을 붙인다")
        run(out)
