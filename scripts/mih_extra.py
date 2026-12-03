"""MIHBench Existence 추가 분석 (CPU, 기존 결과 파일만. 레포 코드 수정 없음).
레포 루트에서:  .venv/bin/python <이 파일>
  1 점수 분포 (정답별 분위수, 임계값별 균형 정확도)
  2 ROC (그림)
  3 같은 FPR에서 반례 재현율: 양성 = 정답 No(반례 있음). FPR = 정답 Yes를 No로 판정한 비율.
    정답 Yes 점수의 f 분위수를 임계값으로 두고, 정답 No 중 그보다 낮은 비율.
  4 COCO val(seed 1) 임계값: 규칙 A = val 의 ∀·∃ 합친 균형 정확도 최대 (b_controls.md 12절 전역 규칙),
    규칙 B = val 의 ∀ 문항만 (양화사를 안다고 가정). MIHBench 정답은 쓰지 않는다.
  5 오류 유형별 교정률을 규칙 A 임계값으로 다시
  6 방법 간 짝지은 차이 (같은 문항 재추출 2,000회, 정답 Yes/No 따로)
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from src import bench_mih as BM  # noqa: E402
from src.dab_eval import load_methods, question_table  # noqa: E402

OUT = os.environ.get("OUT", "results/mihbench/analysis/extra")
FIG = os.environ.get("FIG", "docs/figs/mihbench")
os.makedirs(OUT, exist_ok=True)
os.makedirs(FIG, exist_ok=True)
NB = 2000
SUBS = ("single_cx", "label_consistent", "official")
FPRS = (0.05, 0.10, 0.20)
KEY = ["바닐라", "DAB α=0.1", "DAB α=0.5", "m1-평균", "m1-min", "m2-평균", "m2-min", "단일 SFT (문항 수 일치)",
       "단일 SFT (노출 일치)", "M1-Mean 학생", "M2-Mean 학생", "M2-Min 학생 (b)", "CE SFT", "GT 학생", "M1-Min 학생"]
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_rows", 400)


def best_threshold(score, yes):
    """scripts/calibrate.py 와 같은 규칙: 균형 정확도 최대 임계값 (pred = score > t), 최대 구간이 여러 개면 첫 구간의 가운데."""
    s = np.unique(score)
    cands = np.concatenate([[s[0] - 1.0], (s[:-1] + s[1:]) / 2, [s[-1] + 1.0]])
    pos, neg = np.sort(score[yes]), np.sort(score[~yes])
    tpr = 1 - np.searchsorted(pos, cands, side="right") / len(pos)
    tnr = np.searchsorted(neg, cands, side="right") / len(neg)
    ba = (tpr + tnr) / 2
    best = ba.max()
    i = int(np.flatnonzero(np.isclose(ba, best, rtol=0, atol=1e-12))[0])
    j = i
    while j + 1 < len(ba) and np.isclose(ba[j + 1], best, rtol=0, atol=1e-12):
        j += 1
    return float((cands[i] + cands[j]) / 2)


# ------------------------------------------------------------------ 점수
Q = BM.load_questions("data/mih/existence.jsonl")
M = BM.find_methods("results/mihbench/raw", "qwen7b")
assert set(KEY) <= set(M), set(KEY) - set(M)

Vq = question_table(1, "val")
VM = load_methods("qwen7b", 1, "val")
fam = Vq.family
rd = lambda p: pd.read_csv(p).drop_duplicates("qid").set_index("qid")  # noqa: E731
m1v = rd("results/coco2017_custom/raw/m1/coco2017_s1_m1_agg_val_qwen7b.csv").reindex(Vq.index)
m2v = rd("results/coco2017_custom/raw/m2/coco2017_s1_m2_post_val_qwen7b.csv").reindex(Vq.index)
mix = lambda a, b: a.where(fam == "forall", b).astype(float)  # noqa: E731   ∀ 는 a, ∃ 는 b
VAL = {"바닐라": VM["base"], "DAB α=0.1": VM["DAB(a=0.1)"], "DAB α=0.5": VM["DAB(a=0.5)"],
       "m1-평균": mix(m1v.m_mean, m1v.m_max), "m1-min": VM["M1"], "m2-평균": mix(m2v.m_mean, m2v.m_max), "m2-min": VM["M2"],
       "단일 SFT (문항 수 일치)": VM["B[single_cnt]"], "단일 SFT (노출 일치)": VM["B[single_exp]"],
       "M1-Mean 학생": VM["B[both_m1mean]"], "M2-Mean 학생": VM["B[both_m2mean]"], "M2-Min 학생 (b)": VM["B[both]"],
       "CE SFT": VM["B[ce]"], "GT 학생": VM["B[both_gt]"], "M1-Min 학생": VM["B[both_m1min]"]}
yv = Vq.yes.to_numpy(bool)
fa = (fam == "forall").to_numpy()
TH = {}
Nv = Vq.N.to_numpy()
for k in KEY:
    v = VAL[k].reindex(Vq.index).to_numpy(float)
    assert not np.isnan(v).any(), k
    # 규칙 C (b_controls.md 12절 "N별"): N마다 ∀·∃ 합친 균형 정확도 최대 임계값 -> log N 직선 -> N=3 에서의 값
    ns = np.array(sorted(set(Nv)))
    perN = np.array([best_threshold(v[Nv == n], yv[Nv == n]) for n in ns])
    sl, ic = np.polyfit(np.log(ns), perN, 1)
    TH[k] = dict(A=best_threshold(v, yv), B=best_threshold(v[fa], yv[fa]), C=float(ic + sl * np.log(3)),
                 **{f"N{n}": t for n, t in zip(ns, perN)})
TH = pd.DataFrame(TH).T
TH.to_csv(f"{OUT}/val_thresholds.csv")


def cx_recall(m, yes, f):
    t = np.quantile(m[yes], f)
    return float((m[~yes] < t).mean())


def pt_metrics(m, yes, thrA, thrB, thrC):
    out = {"auc": BM.auc(m, yes)}
    for f in FPRS:
        out[f"rec@{int(f * 100)}"] = cx_recall(m, yes, f)
    for nm, t in (("0", 0.0), ("A", thrA), ("B", thrB), ("C", thrC)):
        p = m > t
        hit, fy = float(p[yes].mean()), float(p[~yes].mean())
        out.update({f"acc_{nm}": float((p == yes).mean()), f"bacc_{nm}": (hit + 1 - fy) / 2,
                    f"hit_{nm}": hit, f"fy_{nm}": fy})
    return out


def ci(v):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    return (np.percentile(v, 2.5), np.percentile(v, 97.5)) if len(v) else (np.nan, np.nan)


PAIRS = [("M1-Min 학생", "M1-Mean 학생"), ("M2-Min 학생 (b)", "M2-Mean 학생"), ("M1-Min 학생", "M2-Min 학생 (b)"),
         ("M1-Mean 학생", "M2-Mean 학생"), ("M1-Min 학생", "GT 학생"), ("M1-Min 학생", "CE SFT"), ("GT 학생", "CE SFT"),
         ("GT 학생", "M1-Mean 학생"), ("CE SFT", "M1-Mean 학생"), ("M1-Min 학생", "단일 SFT (노출 일치)"),
         ("GT 학생", "단일 SFT (노출 일치)"), ("M1-Mean 학생", "단일 SFT (노출 일치)"), ("m1-min", "M1-Min 학생"),
         ("m1-min", "m1-평균"), ("M1-Min 학생", "바닐라"), ("M1-Mean 학생", "바닐라"), ("단일 SFT (노출 일치)", "바닐라"),
         ("DAB α=0.5", "바닐라")]
PM = ["auc", "rec@10", "bacc_0", "bacc_A", "bacc_C", "fix_B_0", "fix_B_C"]
MAT = ["바닐라", "단일 SFT (노출 일치)", "M2-Mean 학생", "M1-Mean 학생", "M2-Min 학생 (b)", "CE SFT", "GT 학생", "M1-Min 학생"]

rng = np.random.default_rng(0)
rows, prow, crow, drow, mrow, catrow = [], [], [], [], [], []
for sub in SUBS:
    d = Q if sub == "official" else Q[Q[sub].astype(bool)]
    yes = (d.answer == "Yes").to_numpy()
    X = {k: M[k].reindex(d.index).to_numpy(float) for k in KEY}
    res = BM.strat_resamples(yes, NB, rng)
    # 1 분포
    for k in KEY:
        for lab, msk in (("Yes", yes), ("No", ~yes)):
            x = X[k][msk]
            q = np.percentile(x, [5, 25, 50, 75, 95])
            drow.append(dict(subset=sub, method=k, answer=lab, n=len(x), mean=x.mean(), q05=q[0], q25=q[1], q50=q[2],
                             q75=q[3], q95=q[4], p_pos=float((x > 0).mean())))
        orc = best_threshold(X[k], yes)
        p = X[k] > orc
        drow.append(dict(subset=sub, method=k, answer="사후 최적 임계값", n=len(yes), mean=orc,
                         p_pos=(float(p[yes].mean()) + 1 - float(p[~yes].mean())) / 2))
    # 오류 범주 (임계값 0, 규칙 A)
    ok = {nm: {k: ((X[k] > t) == yes) for k, t in zip(KEY, ts)}
          for nm, ts in (("0", [0.0] * len(KEY)), ("A", [TH.loc[k, "A"] for k in KEY]), ("C", [TH.loc[k, "C"] for k in KEY]))}
    cats = {nm: BM.error_categories(ok[nm]["바닐라"], ok[nm]["m1-min"]) for nm in ok}
    for nm, c in cats.items():
        for cc in "ABCD":
            catrow.append(dict(subset=sub, thr=nm, cat=cc, n=int((c == cc).sum()), n_yes=int(((c == cc) & yes).sum()),
                               n_no=int(((c == cc) & ~yes).sum())))
    # 점추정
    P = {k: pt_metrics(X[k], yes, TH.loc[k, "A"], TH.loc[k, "B"], TH.loc[k, "C"]) for k in KEY}
    for k in KEY:
        for nm in ("0", "A", "C"):
            for mt, v in BM.correction_rates(ok[nm][k], cats[nm], yes).items():
                P[k][f"{mt}_{nm}"] = v
    # 재추출
    Bs = {k: [] for k in KEY}
    for i in res:
        y = yes[i]
        ci_ = {nm: cats[nm][i] for nm in cats}
        for k in KEY:
            r = pt_metrics(X[k][i], y, TH.loc[k, "A"], TH.loc[k, "B"], TH.loc[k, "C"])
            for nm in ("0", "A", "C"):
                for mt, v in BM.correction_rates(ok[nm][k][i], ci_[nm], y).items():
                    r[f"{mt}_{nm}"] = v
            Bs[k].append(r)
    for k in KEY:
        for mt, v in P[k].items():
            lo, hi = ci([b[mt] for b in Bs[k]])
            rows.append(dict(subset=sub, method=k, metric=mt, value=v, lo=lo, hi=hi))
    for a, b in PAIRS:
        for mt in PM:
            lo, hi = ci([x[mt] - y[mt] for x, y in zip(Bs[a], Bs[b])])
            prow.append(dict(subset=sub, a=a, b=b, metric=mt, diff=P[a][mt] - P[b][mt], lo=lo, hi=hi))
    if sub == "single_cx":
        for a in MAT:
            for b in MAT:
                if a == b:
                    continue
                for mt in ("auc", "rec@10"):
                    lo, hi = ci([x[mt] - y[mt] for x, y in zip(Bs[a], Bs[b])])
                    mrow.append(dict(a=a, b=b, metric=mt, diff=P[a][mt] - P[b][mt], lo=lo, hi=hi))
    # 그림용 저장
    if sub in ("single_cx", "label_consistent"):
        pd.DataFrame({**{k: X[k] for k in KEY}, "yes": yes}, index=d.index).to_csv(f"{OUT}/scores_{sub}.csv")

R, PR, D, MX, CT = map(pd.DataFrame, (rows, prow, drow, mrow, catrow))
for nm, df in (("metrics", R), ("pairs", PR), ("dist", D), ("auc_matrix", MX), ("categories", CT)):
    df.to_csv(f"{OUT}/{nm}.csv", index=False)

f2 = lambda v: f"{v:.3f}"  # noqa: E731
pc = lambda r: f"{r.value * 100:.1f} [{r.lo * 100:.1f}, {r.hi * 100:.1f}]"  # noqa: E731
print("== COCO val(seed 1) 임계값: A = ∀·∃ 합친 균형 정확도, B = ∀ 만, C = N별(log N 직선, N=3)")
print(TH.round(2).to_string())
for sub in SUBS:
    r = R[R.subset == sub]
    g = lambda k, mt: r[(r.method == k) & (r.metric == mt)].iloc[0]  # noqa: E731
    print(f"\n######## {sub}")
    print("-- 1 분포: 정답 Yes / No 의 중앙값 [25%, 75%], m > 0 비율, 사후 최적 임계값(MIHBench 정답으로 고름, 참고)")
    dd = D[D.subset == sub]
    t = []
    for k in KEY:
        y_, n_ = dd[(dd.method == k) & (dd.answer == "Yes")].iloc[0], dd[(dd.method == k) & (dd.answer == "No")].iloc[0]
        o = dd[(dd.method == k) & (dd.answer == "사후 최적 임계값")].iloc[0]
        t.append({"방법": k, "Yes 중앙값 [25,75]": f"{y_.q50:+.2f} [{y_.q25:+.2f}, {y_.q75:+.2f}]",
                  "No 중앙값 [25,75]": f"{n_.q50:+.2f} [{n_.q25:+.2f}, {n_.q75:+.2f}]",
                  "Yes m>0": f"{y_.p_pos * 100:.1f}", "No m>0": f"{n_.p_pos * 100:.1f}",
                  "val 임계값 A / B": f"{TH.loc[k, 'A']:+.2f} / {TH.loc[k, 'B']:+.2f}",
                  "사후 최적 임계값": f"{o['mean']:+.2f}", "사후 최적 균형 정확도": f"{o.p_pos * 100:.1f}"})
    print(pd.DataFrame(t).to_string(index=False))
    print("-- 3 반례 재현율 (양성 = 정답 No) at FPR 5 / 10 / 20%, AUC")
    print(pd.DataFrame([{"방법": k, **{f"FPR {int(f * 100)}%": pc(g(k, f"rec@{int(f * 100)}")) for f in FPRS},
                         "AUC": f"{g(k, 'auc').value:.3f} [{g(k, 'auc').lo:.3f}, {g(k, 'auc').hi:.3f}]"} for k in KEY]).to_string(index=False))
    print("-- 4 임계값별 균형 정확도 / 정확도 / 거짓 Yes / 적중 (%): 0 | val A | val B | val C")
    t = []
    for k in KEY:
        row = {"방법": k}
        for nm in ("0", "A", "B", "C"):
            row[f"균형정확도 {nm}"] = pc(g(k, f"bacc_{nm}"))
            row[f"정확도·거짓Yes·적중 {nm}"] = f"{g(k, f'acc_{nm}').value * 100:.1f} / {g(k, f'fy_{nm}').value * 100:.1f} / {g(k, f'hit_{nm}').value * 100:.1f}"
        t.append(row)
    print(pd.DataFrame(t).to_string(index=False))
    print("-- 5 오류 범주 (임계값 0 / A / C):")
    print(CT[CT.subset == sub].pivot_table(index="cat", columns="thr", values=["n", "n_yes", "n_no"]).to_string())
    print("-- 5 교정률 (%): B 교정 [CI], B 중 No, B 중 Yes, C 교정, 손상률 | 임계값 C (그리고 0, A 의 B 교정)")
    t = []
    for k in KEY:
        if k == "바닐라":
            continue
        t.append({"방법": k, "B 교정 C": pc(g(k, "fix_B_C")), "B-No C": f"{g(k, 'fix_B_no_C').value * 100:.1f}",
                  "B-Yes C": f"{g(k, 'fix_B_yes_C').value * 100:.1f}", "C 교정 C": f"{g(k, 'fix_C_C').value * 100:.1f}",
                  "손상률 C": pc(g(k, "damage_C")), "B 교정 0": f"{g(k, 'fix_B_0').value * 100:.1f}",
                  "B 교정 A": f"{g(k, 'fix_B_A').value * 100:.1f}"})
    print(pd.DataFrame(t).to_string(index=False))
    print("-- 6 짝지은 차이 (a − b) [95% CI]")
    pp = PR[PR.subset == sub].copy()
    pp["값"] = [f"{r.diff:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]" + (" *" if (r.lo > 0 or r.hi < 0) else "")
               for r in pp.itertuples()]
    pp["쌍"] = pp.a + " − " + pp.b
    print(pp.pivot_table(index="쌍", columns="metric", values="값", aggfunc="first")
          .reindex([f"{a} − {b}" for a, b in PAIRS])[PM].to_string())
print("\n######## single_cx AUC 짝지은 차이 행렬 (행 − 열, * = CI 가 0 밖)")
mx = MX[MX.metric == "auc"].copy()
mx["v"] = [f"{r.diff:+.3f}" + ("*" if (r.lo > 0 or r.hi < 0) else "") for r in mx.itertuples()]
print(mx.pivot(index="a", columns="b", values="v").reindex(index=MAT, columns=MAT).fillna("—").to_string())
mx = MX[MX.metric == "rec@10"].copy()
mx["v"] = [f"{r.diff * 100:+.1f}" + ("*" if (r.lo > 0 or r.hi < 0) else "") for r in mx.itertuples()]
print("\n######## single_cx 반례 재현율 @FPR10% 짝지은 차이 행렬 (%p, 행 − 열)")
print(mx.pivot(index="a", columns="b", values="v").reindex(index=MAT, columns=MAT).fillna("—").to_string())
