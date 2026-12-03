"""Visual Haystacks 추가 분석 C01–C10 (CPU, 기존 결과 파일만. 레포 코드 수정 없음). 레포 루트에서 실행.
  C01 지표 정의 확인          C02 혼동 행렬·Yes 비율         C03 정답별 점수 분포
  C04 COCO val 임계값 전이    C05 ROC (그림은 vhs_figs.py)    C06 같은 FPR에서 반례 재현율
  C07 ALL·ANY 정답 유형별     C08 사진 수별                    C09 Oracle 분해 (사진별 판독 + 정답 기준 사진)
  C10 오류 교정률·손상률
재추출: (기준 물체, 대상 물체) 묶음 단위 2,000회. 임계값 규칙은 mih_extra.py 와 같다.
  A = COCO val ∀·∃ 합친 균형 정확도 최대, B = 같은 질문 형식(∀ 또는 ∃)만, C = N별 최적값의 log N 직선을 문항의 N 에 적용.
  반례 재현율: 양성 = 정답 No. FPR = 정답 Yes 를 No 로 판정한 비율. 정답 Yes 점수의 f 분위수를 임계값으로.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from src import bench_common as BC  # noqa: E402
from src import bench_mih as BM  # noqa: E402
from src import bench_vhs as BV  # noqa: E402
from src.dab_eval import load_methods, question_table  # noqa: E402

OUT = os.environ.get("OUT", "results/vhs/analysis/extra")
os.makedirs(OUT, exist_ok=True)
NB = 2000
FPRS = (0.05, 0.10, 0.20)
KEY = ["바닐라", "DAB α=0.1", "DAB α=0.5", "m1-규칙", "단일 SFT (문항 수 일치)", "단일 SFT (노출 일치)", "M2-Mean 학생",
       "M1-Mean 학생", "M2-Min 학생 (b)", "CE SFT", "GT 학생", "M1-Min 학생"]
PAIRS = [("M1-Min 학생", "M1-Mean 학생"), ("M2-Min 학생 (b)", "M2-Mean 학생"), ("M1-Min 학생", "바닐라"),
         ("M2-Min 학생 (b)", "바닐라"), ("CE SFT", "M1-Min 학생"), ("GT 학생", "M1-Min 학생"), ("CE SFT", "GT 학생"),
         ("m1-규칙", "바닐라"), ("m1-규칙", "M1-Min 학생"), ("단일 SFT (노출 일치)", "바닐라")]
PM = ["auc", "rec@10", "bacc_0", "bacc_A", "bacc_C"]
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 50)
pd.set_option("display.max_rows", 500)
L = []  # 보고서 줄


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    L.append(s)


def best_threshold(score, yes):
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


def ci(v):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) else (np.nan, np.nan)


# ------------------------------------------------------------------ VHs 점수
Q = pd.DataFrame([json.loads(l) for l in open("data/vhs/quant.jsonl")]).set_index("qid")
single = pd.read_csv("results/vhs/raw/vhs_m1_single_qwen7b.csv").drop_duplicates("key").set_index("key")
M = BC.find_methods("results/vhs/raw", "qwen7b", "vhs", {"m1-규칙": BV.m1_scores(single.reset_index(), Q)})
assert set(KEY) <= set(M), set(KEY) - set(M)
X_all = {k: M[k].reindex(Q.index).to_numpy(float) for k in KEY}
for k, x in X_all.items():
    assert not np.isnan(x).any(), k
yes_all = (Q.answer == "Yes").to_numpy()
fam_all, N_all = Q.family.to_numpy(), Q.N.to_numpy()
say("anchor_positions == needle_positions 인 문항 비율:",
    f"{np.mean([sorted(a) == sorted(b) for a, b in zip(Q.anchor_positions, Q.needle_positions)]):.4f}")

# ------------------------------------------------------------------ COCO val 임계값 (seed 1)
Vq = question_table(1, "val")
VM = load_methods("qwen7b", 1, "val")
VAL = {"바닐라": VM["base"], "DAB α=0.1": VM["DAB(a=0.1)"], "DAB α=0.5": VM["DAB(a=0.5)"], "m1-규칙": VM["M1"],
       "단일 SFT (문항 수 일치)": VM["B[single_cnt]"], "단일 SFT (노출 일치)": VM["B[single_exp]"],
       "M1-Mean 학생": VM["B[both_m1mean]"], "M2-Mean 학생": VM["B[both_m2mean]"], "M2-Min 학생 (b)": VM["B[both]"],
       "CE SFT": VM["B[ce]"], "GT 학생": VM["B[both_gt]"], "M1-Min 학생": VM["B[both_m1min]"]}
yv = Vq.yes.to_numpy(bool)
fv = Vq.family.to_numpy()
Nv = Vq.N.to_numpy()
TH = {}
for k in KEY:
    v = VAL[k].reindex(Vq.index).to_numpy(float)
    assert not np.isnan(v).any(), k
    ns = np.array(sorted(set(Nv)))
    perN = np.array([best_threshold(v[Nv == n], yv[Nv == n]) for n in ns])
    sl, ic = np.polyfit(np.log(ns), perN, 1)
    TH[k] = dict(A=best_threshold(v, yv), B_forall=best_threshold(v[fv == "forall"], yv[fv == "forall"]),
                 B_exists=best_threshold(v[fv == "exists"], yv[fv == "exists"]), C_ic=float(ic), C_sl=float(sl),
                 C5=float(ic + sl * np.log(5)), C10=float(ic + sl * np.log(10)), C20=float(ic + sl * np.log(20)),
                 **{f"valN{n}": t for n, t in zip(ns, perN)})
TH = pd.DataFrame(TH).T
TH.to_csv(f"{OUT}/val_thresholds.csv")


def thr_vec(k, fam, N):
    """문항별 임계값 (A, B, C)."""
    A = np.full(len(N), TH.loc[k, "A"])
    B = np.where(fam == "forall", TH.loc[k, "B_forall"], TH.loc[k, "B_exists"])
    C = TH.loc[k, "C_ic"] + TH.loc[k, "C_sl"] * np.log(N)
    return A, B, C


def cx_recall(m, yes, f):
    t = np.quantile(m[yes], f)
    return float((m[~yes] < t).mean())


def pt_metrics(m, yes, tA, tB, tC):
    out = {"auc": BM.auc(m, yes)}
    for f in FPRS:
        out[f"rec@{int(f * 100)}"] = cx_recall(m, yes, f)
    for nm, t in (("0", np.zeros(len(m))), ("A", tA), ("B", tB), ("C", tC)):
        p = m > t
        hit, fy = float(p[yes].mean()), float(p[~yes].mean())
        out.update({f"acc_{nm}": float((p == yes).mean()), f"bacc_{nm}": (hit + 1 - fy) / 2, f"hit_{nm}": hit,
                    f"fy_{nm}": fy, f"yr_{nm}": float(p.mean())})
    return out


# ------------------------------------------------------------------ 부분집합별 계산
SUBS = {f"{f}_{n}": (fam_all == f) & ((N_all == int(n[1:])) if n != "all" else True)
        for f in ("forall", "exists") for n in ("all", "N5", "N10", "N20")}
rng = np.random.default_rng(0)
rows, prow, drow, cmrow, catrow, corrow = [], [], [], [], [], []
for sub, msk in SUBS.items():
    idx = np.flatnonzero(msk)
    yes, fam, N = yes_all[idx], fam_all[idx], N_all[idx]
    X = {k: X_all[k][idx] for k in KEY}
    T = {k: thr_vec(k, fam, N) for k in KEY}
    res = BC.cluster_resamples(Q.cluster.to_numpy()[idx], NB, rng)
    # C02 혼동 행렬 (임계값 0, C)
    for k in KEY:
        for nm, t in (("0", np.zeros(len(idx))), ("C", T[k][2])):
            p = X[k] > t
            cmrow.append(dict(subset=sub, method=k, thr=nm, TP=int((p & yes).sum()), FN=int((~p & yes).sum()),
                              FP=int((p & ~yes).sum()), TN=int((~p & ~yes).sum()), yes_ratio=float(p.mean())))
    # C03 분포
    for k in KEY:
        for lab, mm in (("Yes", yes), ("No", ~yes)):
            x = X[k][mm]
            q = np.percentile(x, [5, 25, 50, 75, 95])
            drow.append(dict(subset=sub, method=k, answer=lab, n=len(x), mean=x.mean(), sd=x.std(), q05=q[0], q25=q[1],
                             q50=q[2], q75=q[3], q95=q[4], p_pos=float((x > 0).mean())))
        orc = best_threshold(X[k], yes)
        p = X[k] > orc
        drow.append(dict(subset=sub, method=k, answer="사후 최적", n=len(yes), mean=orc,
                         p_pos=(float(p[yes].mean()) + 1 - float(p[~yes].mean())) / 2,
                         q50=float(np.median(X[k]))))
    # C10 범주 (바닐라 × m1-규칙) 임계값 0 과 C
    ok = {nm: {k: ((X[k] > (0 if nm == "0" else T[k][2])) == yes) for k in KEY} for nm in ("0", "C")}
    cats = {nm: BM.error_categories(ok[nm]["바닐라"], ok[nm]["m1-규칙"]) for nm in ok}
    for nm, c in cats.items():
        for cc in "ABCD":
            catrow.append(dict(subset=sub, thr=nm, cat=cc, n=int((c == cc).sum()), n_yes=int(((c == cc) & yes).sum()),
                               n_no=int(((c == cc) & ~yes).sum())))
    P = {k: pt_metrics(X[k], yes, *T[k]) for k in KEY}
    for k in KEY:
        for nm in ("0", "C"):
            for mt, v in BM.correction_rates(ok[nm][k], cats[nm], yes).items():
                P[k][f"{mt}_{nm}"] = v
    Bs = {k: [] for k in KEY}
    for i in res:
        y = yes[i]
        for k in KEY:
            r = pt_metrics(X[k][i], y, T[k][0][i], T[k][1][i], T[k][2][i])
            for nm in ("0", "C"):
                for mt, v in BM.correction_rates(ok[nm][k][i], cats[nm][i], y).items():
                    r[f"{mt}_{nm}"] = v
            Bs[k].append(r)
    for k in KEY:
        for mt, v in P[k].items():
            lo, hi = ci([b[mt] for b in Bs[k]])
            rows.append(dict(subset=sub, method=k, metric=mt, value=v, lo=lo, hi=hi, n=len(idx), n_yes=int(yes.sum())))
    for a, b in PAIRS:
        for mt in PM:
            lo, hi = ci([x[mt] - z[mt] for x, z in zip(Bs[a], Bs[b])])
            prow.append(dict(subset=sub, a=a, b=b, metric=mt, diff=P[a][mt] - P[b][mt], lo=lo, hi=hi))
    if sub in ("forall_all", "exists_all"):
        pd.DataFrame({**{k: X[k] for k in KEY}, "yes": yes, "N": N,
                      **{f"thrC::{k}": T[k][2] for k in KEY}}, index=Q.index[idx]).to_csv(f"{OUT}/scores_{sub}.csv")
    print(sub, "done", file=sys.stderr)

R, PR, D, CM, CT = map(pd.DataFrame, (rows, prow, drow, cmrow, catrow))
for nm, df in (("metrics", R), ("pairs", PR), ("dist", D), ("confusion", CM), ("categories", CT)):
    df.to_csv(f"{OUT}/{nm}.csv", index=False)
g = lambda sub, k, mt: R[(R.subset == sub) & (R.method == k) & (R.metric == mt)].iloc[0]  # noqa: E731
pc = lambda r: f"{r.value * 100:.1f} [{r.lo * 100:.1f}, {r.hi * 100:.1f}]"  # noqa: E731
p1 = lambda r: f"{r.value * 100:.1f}"  # noqa: E731

# ------------------------------------------------------------------ 보고
say("\n######## C01 지표 정의 (src/bench_mih.py metrics): pred = m > 0. 적중(hit) = 정답 Yes 중 Yes 비율 (= Yes 재현율, TPR).")
say("거짓 Yes(fy) = 정답 No 중 Yes 비율 (FPR). 균형 정확도 = (적중 + 1 − 거짓 Yes)/2. 정확도 = 전체 정답 비율.")
for sub in ("forall_all", "exists_all"):
    t = [{"방법": k, "정확도": p1(g(sub, k, "acc_0")), "균형 정확도": p1(g(sub, k, "bacc_0")), "Yes 재현율(적중)": p1(g(sub, k, "hit_0")),
          "No 재현율": f"{(1 - g(sub, k, 'fy_0').value) * 100:.1f}", "거짓 Yes": p1(g(sub, k, "fy_0")),
          "Yes 비율": p1(g(sub, k, "yr_0"))} for k in KEY]
    say(f"-- {sub} (%), 임계값 0"), say(pd.DataFrame(t).to_string(index=False))

say("\n######## C02 혼동 행렬 (임계값 0 / COCO val 규칙 C)")
for sub in ("forall_all", "exists_all"):
    c = CM[CM.subset == sub]
    t = []
    for k in KEY:
        a, b = c[(c.method == k) & (c.thr == "0")].iloc[0], c[(c.method == k) & (c.thr == "C")].iloc[0]
        t.append({"방법": k, "TP/FN/FP/TN (0)": f"{a.TP}/{a.FN}/{a.FP}/{a.TN}", "Yes 비율 (0)": f"{a.yes_ratio * 100:.1f}",
                  "TP/FN/FP/TN (C)": f"{b.TP}/{b.FN}/{b.FP}/{b.TN}", "Yes 비율 (C)": f"{b.yes_ratio * 100:.1f}"})
    say(f"-- {sub}"), say(pd.DataFrame(t).to_string(index=False))

say("\n######## C03 정답별 점수 분포: 중앙값 [25%, 75%], 평균(표준편차), m>0 비율, 분리(중앙값 차), 사후 최적 임계값(VHs 정답으로 고름, 참고)")
for sub in ("forall_all", "exists_all"):
    dd = D[D.subset == sub]
    t = []
    for k in KEY:
        y_, n_ = dd[(dd.method == k) & (dd.answer == "Yes")].iloc[0], dd[(dd.method == k) & (dd.answer == "No")].iloc[0]
        o = dd[(dd.method == k) & (dd.answer == "사후 최적")].iloc[0]
        t.append({"방법": k, "Yes 중앙값 [25,75]": f"{y_.q50:+.2f} [{y_.q25:+.2f}, {y_.q75:+.2f}]",
                  "No 중앙값 [25,75]": f"{n_.q50:+.2f} [{n_.q25:+.2f}, {n_.q75:+.2f}]",
                  "Yes 평균(sd)": f"{y_['mean']:+.2f} ({y_.sd:.2f})", "No 평균(sd)": f"{n_['mean']:+.2f} ({n_.sd:.2f})",
                  "Yes m>0": f"{y_.p_pos * 100:.1f}", "No m>0": f"{n_.p_pos * 100:.1f}", "중앙값 차": f"{y_.q50 - n_.q50:+.2f}",
                  "전체 중앙값": f"{o.q50:+.2f}", "사후 최적 임계값 / 균형 정확도": f"{o['mean']:+.2f} / {o.p_pos * 100:.1f}"})
    say(f"-- {sub}"), say(pd.DataFrame(t).to_string(index=False))

say("\n######## C04 COCO val(seed 1) 임계값과 VHs 적용")
say(TH[["A", "B_forall", "B_exists", "C5", "C10", "C20", "valN2", "valN8"]].round(2).to_string())
for sub in ("forall_all", "exists_all"):
    t = []
    for k in KEY:
        o = D[(D.subset == sub) & (D.method == k) & (D.answer == "사후 최적")].iloc[0]
        t.append({"방법": k, **{f"균형정확도 {nm}": pc(g(sub, k, f"bacc_{nm}")) for nm in ("0", "A", "B", "C")},
                  "사후 최적": f"{o.p_pos * 100:.1f}",
                  "거짓Yes·적중 0": f"{p1(g(sub, k, 'fy_0'))} / {p1(g(sub, k, 'hit_0'))}",
                  "거짓Yes·적중 C": f"{p1(g(sub, k, 'fy_C'))} / {p1(g(sub, k, 'hit_C'))}"})
    say(f"-- {sub} (%)"), say(pd.DataFrame(t).to_string(index=False))

say("\n######## C06 반례 재현율 (양성 = 정답 No) at FPR 5 / 10 / 20%")
for sub in ("forall_all", "exists_all"):
    t = [{"방법": k, **{f"FPR {int(f * 100)}%": pc(g(sub, k, f"rec@{int(f * 100)}")) for f in FPRS},
          "AUC": f"{g(sub, k, 'auc').value:.3f} [{g(sub, k, 'auc').lo:.3f}, {g(sub, k, 'auc').hi:.3f}]"} for k in KEY]
    say(f"-- {sub}"), say(pd.DataFrame(t).to_string(index=False))

say("\n######## C08 사진 수별: AUC / 반례 재현율@FPR10 / 균형 정확도(0) / 적중(0) / 거짓 Yes(0)")
for f in ("forall", "exists"):
    t = []
    for k in KEY:
        row = {"방법": k}
        for n in ("N5", "N10", "N20"):
            s = f"{f}_{n}"
            row[n] = (f"{g(s, k, 'auc').value:.3f} / {p1(g(s, k, 'rec@10'))} / {p1(g(s, k, 'bacc_0'))} / "
                      f"{p1(g(s, k, 'hit_0'))} / {p1(g(s, k, 'fy_0'))}")
        t.append(row)
    say(f"-- {f}"), say(pd.DataFrame(t).to_string(index=False))

say("\n######## C10 오류 범주 (바닐라 × 사진별 분해) 와 교정률 (임계값 0 / 규칙 C)")
for sub in ("forall_all", "exists_all"):
    say(f"-- {sub} 범주"), say(CT[CT.subset == sub].pivot_table(index="cat", columns="thr", values=["n", "n_yes", "n_no"]).to_string())
    t = []
    for k in KEY:
        if k == "바닐라":
            continue
        row = {"방법": k}
        for nm in ("0", "C"):
            row[f"B 교정 {nm}"] = pc(g(sub, k, f"fix_B_{nm}"))
            row[f"C 교정 {nm}"] = p1(g(sub, k, f"fix_C_{nm}"))
            row[f"손상 {nm}"] = pc(g(sub, k, f"damage_{nm}"))
        t.append(row)
    say(pd.DataFrame(t).to_string(index=False))

say("\n######## 짝지은 차이 (a − b) [95% CI]")
for sub in ("forall_all", "exists_all", "forall_N5", "forall_N10", "forall_N20"):
    pp = PR[PR.subset == sub].copy()
    pp["값"] = [f"{r.diff:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]" + ("*" if (r.lo > 0 or r.hi < 0) else "") for r in pp.itertuples()]
    pp["쌍"] = pp.a + " − " + pp.b
    say(f"-- {sub}")
    say(pp.pivot_table(index="쌍", columns="metric", values="값", aggfunc="first").reindex([f"{a} − {b}" for a, b in PAIRS])[PM].to_string())

# ------------------------------------------------------------------ C07 정답 유형별
anc = Q.anchor_positions.map(len).to_numpy()
hitc = np.array([len(set(a) & set(p)) for a, p in zip(Q.anchor_positions, Q.present_positions)])
dT = np.array([len(set(p) - set(a)) for a, p in zip(Q.anchor_positions, Q.present_positions)])  # 대상이 든 방해 사진
dnoT = N_all - anc - dT  # 대상이 없는 방해 사진
typ = np.where(fam_all == "forall",
               np.where(yes_all, [f"∀ Yes: 기준 {a}장 모두 있음" for a in anc], [f"∀ No: 기준 {a}장 중 {h}장" for a, h in zip(anc, hitc)]),
               np.where(yes_all, [f"∃ Yes: 기준 {a}장 중 {h}장" for a, h in zip(anc, hitc)], [f"∃ No: 기준 {a}장 중 0장" for a in anc]))
say("\n######## C07 정답 유형별: 문항 수, 방법별 점수 중앙값 (m>0 비율 %)")
SH = ["바닐라", "m1-규칙", "단일 SFT (노출 일치)", "M1-Mean 학생", "M2-Min 학생 (b)", "M1-Min 학생", "GT 학생", "CE SFT"]
t = []
for ty in sorted(set(typ)):
    mm = typ == ty
    t.append({"유형": ty, "n": int(mm.sum()), **{k: f"{np.median(X_all[k][mm]):+.2f} ({(X_all[k][mm] > 0).mean() * 100:.0f})" for k in SH}})
TY = pd.DataFrame(t)
TY.to_csv(f"{OUT}/types.csv", index=False)
say(TY.to_string(index=False))
say("\n-- 유형별 AUC (같은 형식의 반대 정답 전체와 비교)")
t = []
for ty in sorted(set(typ)):
    mm = typ == ty
    f = "forall" if ty.startswith("∀") else "exists"
    other = (fam_all == f) & (yes_all != yes_all[mm][0])
    sel = mm | other
    t.append({"유형": ty, **{k: f"{BM.auc(X_all[k][sel], yes_all[sel]):.3f}" for k in SH}})
say(pd.DataFrame(t).to_string(index=False))
say("\n-- 조건 무시 진단: 방해 사진(기준 물체 없음)의 대상 유무별")
t = []
for lab, mm in (("∀ Yes, 대상 없는 방해 사진 0장", (fam_all == "forall") & yes_all & (dnoT == 0)),
                ("∀ Yes, 대상 없는 방해 사진 ≥1장", (fam_all == "forall") & yes_all & (dnoT >= 1)),
                ("∃ No, 대상 든 방해 사진 0장", (fam_all == "exists") & ~yes_all & (dT == 0)),
                ("∃ No, 대상 든 방해 사진 ≥1장", (fam_all == "exists") & ~yes_all & (dT >= 1))):
    t.append({"조건": lab, "n": int(mm.sum()), **{k: f"{np.median(X_all[k][mm]):+.2f} ({(X_all[k][mm] > 0).mean() * 100:.0f})" for k in SH}})
say(pd.DataFrame(t).to_string(index=False))

# ------------------------------------------------------------------ C09 Oracle 분해 (사진별 판독)
sv = single["m"].astype(float)
pres_flag = single["present"].astype(int)
say("\n######## C09 사진별 판독 자체의 정확도 (단일 사진 질문, 바닐라)")
for role, col in (("기준 물체", "anchor"), ("대상 물체", "target")):
    keys = {f"{getattr(r, col).replace(' ', '_')}|{i}" for r in Q.itertuples() for i in r.image_ids}
    kk = sorted(keys & set(sv.index))
    x, y = sv[kk].to_numpy(), pres_flag[kk].to_numpy().astype(bool)
    say(f"  {role}: 판독 {len(kk):,}개 (있음 {y.sum():,}), AUC {BM.auc(x, y):.3f}, 있음 재현율 {(x[y] > 0).mean() * 100:.1f}%, "
        f"없음 재현율 {(x[~y] <= 0).mean() * 100:.1f}%")

BIG = 10.0
V = {}
for qid, r in Q.iterrows():
    a = np.array([sv[f"{r.anchor.replace(' ', '_')}|{i}"] for i in r.image_ids])
    t_ = np.array([sv[f"{r.target.replace(' ', '_')}|{i}"] for i in r.image_ids])
    A = np.zeros(r.N, bool)
    A[r.anchor_positions] = True
    Tg = np.zeros(r.N, bool)
    Tg[r.present_positions] = True
    Ag, Tgs = np.where(A, BIG, -BIG), np.where(Tg, BIG, -BIG)
    fa_ = r.family == "forall"
    agg = (lambda v: float(np.min(v))) if fa_ else (lambda v: float(np.max(v)))
    comb = (lambda aa, tt: np.maximum(-aa, tt)) if fa_ else (lambda aa, tt: np.minimum(aa, tt))
    V[qid] = {
        "① 모델 검색 + 모델 판독 + 규칙 (= 사진별 분해)": agg(comb(a, t_)),
        "② 정답 검색 + 모델 판독 + 규칙": agg(t_[A]),
        "③ 정답 검색 + 모델 판독 + 평균": float(np.mean(t_[A])),
        "④ 모델 검색 + 정답 판독 + 규칙": agg(comb(a, Tgs)),
        "⑤ 검색 없음(모든 사진) + 모델 판독 + 규칙": agg(t_),
        "⑥ 검색 없음(모든 사진) + 모델 판독 + 평균": float(np.mean(t_)),
    }
OV = pd.DataFrame(V).T.reindex(Q.index)
OV["바닐라 (여러 장 한 번에)"] = X_all["바닐라"]
OV["M1-Min 학생 (여러 장 한 번에)"] = X_all["M1-Min 학생"]
OV["CE SFT (여러 장 한 번에)"] = X_all["CE SFT"]
OV.to_csv(f"{OUT}/oracle_scores.csv")
say("\n######## C09 Oracle 분해: AUC (∀ 합 / N=5 / 10 / 20 | ∃ 합 / N=5 / 10 / 20), 균형 정확도(임계값 0) 합")
rng = np.random.default_rng(1)
t = []
for col in OV.columns:
    row = {"방식": col}
    for f in ("forall", "exists"):
        vals = []
        for n in (None, 5, 10, 20):
            mm = (fam_all == f) & ((N_all == n) if n else True)
            vals.append(f"{BM.auc(OV[col].to_numpy()[mm], yes_all[mm]):.3f}")
        mm = fam_all == f
        row[f"{f} AUC 합/5/10/20"] = " / ".join(vals)
        row[f"{f} 균형정확도(0)"] = f"{BM.metrics(OV[col].to_numpy()[mm], yes_all[mm])['bacc'] * 100:.1f}"
    t.append(row)
say(pd.DataFrame(t).to_string(index=False))
say("\n-- Oracle 분해 짝지은 AUC 차이 [95% CI] (N 합침)")
OP = [("② 정답 검색 + 모델 판독 + 규칙", "① 모델 검색 + 모델 판독 + 규칙 (= 사진별 분해)"),
      ("④ 모델 검색 + 정답 판독 + 규칙", "① 모델 검색 + 모델 판독 + 규칙 (= 사진별 분해)"),
      ("② 정답 검색 + 모델 판독 + 규칙", "③ 정답 검색 + 모델 판독 + 평균"),
      ("① 모델 검색 + 모델 판독 + 규칙 (= 사진별 분해)", "⑤ 검색 없음(모든 사진) + 모델 판독 + 규칙"),
      ("① 모델 검색 + 모델 판독 + 규칙 (= 사진별 분해)", "바닐라 (여러 장 한 번에)")]
for f in ("forall", "exists"):
    mm = np.flatnonzero(fam_all == f)
    rs = BC.cluster_resamples(Q.cluster.to_numpy()[mm], NB, rng)
    y = yes_all[mm]
    for a, b in OP:
        xa, xb = OV[a].to_numpy()[mm], OV[b].to_numpy()[mm]
        pt = BM.auc(xa, y) - BM.auc(xb, y)
        lo, hi = ci([BM.auc(xa[i], y[i]) - BM.auc(xb[i], y[i]) for i in rs])
        say(f"  {f}: {a} − {b}: {pt:+.3f} [{lo:+.3f}, {hi:+.3f}]" + ("*" if lo > 0 or hi < 0 else ""))

open(f"{OUT}/report.txt", "w").write("\n".join(L))
print("SAVED", OUT, file=sys.stderr)
