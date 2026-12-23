"""FOCUS 기준선 집계 (docs/focus_baseline.md): Qwen2.5-VL-7B, 분할 1. 레포 루트에서 실행한다.
python scripts/focus_eval.py select        # val 4회 -> (λ*, α*) 선택. 출력 val_grid.csv, selected.json, test_lams.txt, select_report.txt
python scripts/focus_eval.py report [nb]   # test -> 표와 P224–P229 판정. 출력 auc.csv diff.csv gamma.csv gamma_diff.csv acc.csv verdicts.csv report.txt
환경 변수 (점검용): FOCUS_RAW (기본 results/coco2017_custom/raw/focus), FOCUS_OUT (기본 results/coco2017_custom/analysis/focus)
- 입력: src.focus_noise 의 출력 coco2017_s1_focus_l{λ}_{val|test}_qwen7b.csv (m_list = 사진 i 만 원본인 입력의 m, m_noise = 참조 입력, m_full = 가리지 않은 입력)
- 논문 집계 (식 4): Σ_i m_i − α·N·m_noise.   min 집계: min_i m_i (FOCUS 가 아니라 우리 쪽 보조 계산. 선택하지 않고 돌린 λ 마다 적는다)
- 선택: val 의 ∀ 문항 AUROC (N 전체) 가 가장 높은 (λ, α). 동점이면 |α| 가 작은 쪽, 그래도 같으면 λ 가 작은 쪽
  selected.json 이 이미 있으면 다시 계산한 값과 같은지만 확인한다 (다르면 덮어쓰지 않고 멈춘다)
- 품질 점검 (어기면 종료 코드 2): 문항 수, ref_lam = 1.0, m_full 이 기존 바닐라와 문항마다 0.05 미만, m_noise 가 λ 가 다른 실행 사이에 0.05 미만
- AUC 의 CI 와 짝지은 차이, γ, 임계값 0 은 scripts/ctrl_ext.py 와 같다 (src.dab_eval.boot: ∀ 는 최소 쌍 단위 재추출)
- 사전 예측 P224–P229 판정 (기준은 docs/focus_baseline.md 7절). 이 파일은 실행 전에 커밋한다. 결과를 보고 후보·규칙·기준을 바꾸지 않는다
결과 파일이 아직 없으면 판정은 "결과 없음" 으로 둔다.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from src.dab_eval import FAMS, _cells, auc, boot, ci_of, diff_of, load_methods, question_table  # noqa: E402

TAG, SEED, NS = "qwen7b", 1, (2, 4, 6, 8)
LAMS = (0.3, 0.5, 0.7, 1.0)                              # λ 후보
ALPHAS = np.round(np.linspace(-0.95, 0.95, 39), 2)       # α 후보 (0.05 간격)
DEF_LAM, DEF_ALPHA = 0.3, 0.4                            # 논문 기본값 (표 C1 의 7B·Mantis, 제거 실험 기본값)
TOL = 0.05
RAW = os.environ.get("FOCUS_RAW", "results/coco2017_custom/raw/focus")
OUT = os.environ.get("FOCUS_OUT", "results/coco2017_custom/analysis/focus")
B, MEAN = "B[both]", "B[both_m2mean]"
REFS = ("base", B, MEAN, "M2")                           # 짝지은 차이의 기준
PREDS = [f"P{k}" for k in range(224, 230)]
LINES: list[str] = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LINES.append(s)


def stop(msg):
    say("ABORT", msg)
    sys.exit(2)


def fpath(lam, split):
    return f"{RAW}/coco2017_s{SEED}_focus_l{lam:.1f}_{split}_{TAG}.csv"


def load(lam, split):
    p = fpath(lam, split)
    if not os.path.exists(p):
        return None
    F = pd.read_csv(p).drop_duplicates("qid").set_index("qid")
    ml = F.m_list.map(lambda s: np.array(json.loads(s), float))
    F["n_img"], F["sum_m"], F["min_m"] = ml.map(len), ml.map(np.sum), ml.map(np.min)
    return F


def focus_score(F, alpha):
    return F.sum_m - alpha * F.n_img * F.m_noise


def check(F, lam, split, Q, base, ref_noise):
    """Q: 이 실행이 가져야 할 문항 표. base: 기존 바닐라 m. ref_noise: 같은 분할의 다른 λ 실행의 m_noise (없으면 None)."""
    miss = Q.index.difference(F.index)
    if len(miss) or len(F) != len(Q):
        stop(f"{split} λ={lam}: 문항 {len(F)}개 (있어야 할 문항 {len(Q)}개, 없는 문항 {len(miss)}개)")
    if not (F.n_img == Q.N.reindex(F.index)).all():
        stop(f"{split} λ={lam}: m_list 길이가 N 과 다른 문항이 있다")
    if "ref_lam" not in F or not np.allclose(F.ref_lam, 1.0) or not np.allclose(F.lam, lam):
        stop(f"{split} λ={lam}: lam 또는 ref_lam 열이 설계와 다르다 (ref_lam 은 1.0 이어야 한다)")
    d = (F.m_full - base.reindex(F.index)).abs()
    flip = int(((F.m_full > 0) != (base.reindex(F.index) > 0)).sum())
    say(f"점검 {split} λ={lam}: 문항 {len(F)}, m_full 대 기존 바닐라 차이 평균 {d.mean():.4f} 최대 {d.max():.4f}, 판정 바뀜 {flip}")
    if not d.notna().all() or d.max() >= TOL:
        stop(f"{split} λ={lam}: m_full 이 기존 바닐라와 {TOL} 이상 다르다")
    if ref_noise is not None:
        dn = (F.m_noise - ref_noise.reindex(F.index)).abs().dropna()
        say(f"점검 {split} λ={lam}: 참조 입력 점수의 실행 간 차이 최대 {dn.max():.4f} (문항 {len(dn)})")
        if dn.max() >= TOL:
            stop(f"{split} λ={lam}: 참조 입력 점수가 다른 λ 실행과 {TOL} 이상 다르다")


def cell_aucs(s, d):
    y = d.yes.to_numpy(bool)
    r = dict(auc=auc(s, y), acc0=float(((s > 0) == d.yes).mean()))
    for n in NS:
        k = (d.N == n).to_numpy()
        r[f"auc_N{n}"] = auc(s[k], y[k])
    return r


# ------------------------------------------------------------------ select: val 에서 (λ*, α*) 를 고른다
def select():
    Q = question_table(SEED, "val")
    A = Q[Q.family == "forall"]
    base = load_methods(TAG, SEED, "val")["base"]
    rows, ref_noise = [], None
    for lam in LAMS:
        F = load(lam, "val")
        if F is None:
            stop(f"val λ={lam} 결과 파일이 없다: {fpath(lam, 'val')}")
        F = F[F.index.isin(A.index)]
        check(F, lam, "val", A, base, ref_noise)
        ref_noise = F.m_noise if ref_noise is None else ref_noise
        d = A.join(F[["n_img", "sum_m", "min_m", "m_noise"]])
        for a in ALPHAS:
            rows.append(dict(lam=lam, rule="paper", alpha=float(a), **cell_aucs(focus_score(d, a), d)))
        rows.append(dict(lam=lam, rule="min", alpha=np.nan, **cell_aucs(d.min_m, d)))
    G = pd.DataFrame(rows)
    P = G[G["rule"] == "paper"].copy()
    P["k"], P["absa"] = P.auc.round(12), P.alpha.abs()
    best = P.sort_values(["k", "absa", "lam"], ascending=[False, True, True]).iloc[0]
    dflt = P[(P.lam == DEF_LAM) & np.isclose(P.alpha, DEF_ALPHA)].iloc[0]
    dA = A.join(base.rename("base"))
    sel = dict(lam=float(best.lam), alpha=float(best.alpha), val_auc=float(best.auc),
               default=dict(lam=DEF_LAM, alpha=DEF_ALPHA, val_auc=float(dflt.auc)),
               val_base_auc=auc(dA.base, dA.yes), n_items=int(len(A)), lams=list(LAMS), n_alpha=int(len(ALPHAS)),
               rule="val ∀ AUROC (N 전체) 최대. 동점이면 |α| 가 작은 쪽, 그래도 같으면 λ 가 작은 쪽")
    os.makedirs(OUT, exist_ok=True)
    sp = f"{OUT}/selected.json"
    if os.path.exists(sp):
        old = json.load(open(sp, encoding="utf-8"))
        if (old["lam"], old["alpha"]) != (sel["lam"], sel["alpha"]):
            stop(f"이미 고정한 선택 (λ={old['lam']}, α={old['alpha']}) 과 다시 계산한 선택 (λ={sel['lam']}, α={sel['alpha']}) 이 다르다")
        say("selected.json 이 이미 있다. 다시 계산한 선택과 같다")
    G.to_csv(f"{OUT}/val_grid.csv", index=False)
    json.dump(sel, open(sp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    with open(f"{OUT}/test_lams.txt", "w") as f:
        f.write(" ".join(sorted({f"{DEF_LAM:.1f}", f"{sel['lam']:.1f}"})) + "\n")
    say(f"\n== val ∀ AUROC (N 전체), 바닐라 {sel['val_base_auc']:.4f}, 문항 {len(A)}")
    say(P.pivot_table(index="alpha", columns="lam", values="auc").round(4).to_string())
    say("\n== λ 별 가장 높은 α (논문 집계) 와 min 집계")
    for lam in LAMS:
        g = P[P.lam == lam].sort_values(["k", "absa"], ascending=[False, True]).iloc[0]
        m = G[(G.lam == lam) & (G["rule"] == "min")].iloc[0]
        say(f"λ={lam}: 논문 집계 α={g.alpha:+.2f} AUROC {g.auc:.4f} (N별 " + " / ".join(f"{g[f'auc_N{n}']:.3f}" for n in NS)
            + f") | min 집계 {m.auc:.4f} (N별 " + " / ".join(f"{m[f'auc_N{n}']:.3f}" for n in NS) + ")")
    say(f"\n논문 기본값 λ={DEF_LAM} α={DEF_ALPHA}: val AUROC {dflt.auc:.4f}")
    say(f"선택 λ*={sel['lam']} α*={sel['alpha']:+.2f}: val AUROC {sel['val_auc']:.4f}")
    say("test 에서 돌릴 λ:", open(f"{OUT}/test_lams.txt").read().strip())
    open(f"{OUT}/select_report.txt", "w", encoding="utf-8").write("\n".join(LINES) + "\n")


# ------------------------------------------------------------------ report: test 표와 판정
def gamma_of(mu):
    return float(-np.polyfit(np.log(NS), np.log(np.maximum(mu, 1e-6)), 1)[0])


def gamma_boot(D, cols, nb, rng):
    """D: 최소 쌍 표 (pair_id, N, 방법별 Δ). N 안에서 최소 쌍을 다시 뽑는다. 모든 방법이 같은 표본을 쓴다."""
    byN = [D[D.N == n].reset_index(drop=True) for n in NS]
    point = {c: gamma_of(np.array([d[c].mean() for d in byN])) for c in cols}
    G = {c: np.empty(nb) for c in cols}
    for b in range(nb):
        ix = [rng.integers(0, len(d), len(d)) for d in byN]
        for c in cols:
            G[c][b] = gamma_of(np.array([d[c].to_numpy()[i].mean() for d, i in zip(byN, ix)]))
    return point, G


def report(nb):
    os.makedirs(OUT, exist_ok=True)
    sp = f"{OUT}/selected.json"
    sel = json.load(open(sp, encoding="utf-8")) if os.path.exists(sp) else None
    Fd = load(DEF_LAM, "test")
    Fs = load(sel["lam"], "test") if sel else None
    if sel is None or Fd is None or Fs is None:
        V = pd.DataFrame([dict(pred=p, verdict="결과 없음", detail="선택 또는 test 결과 파일이 아직 없다") for p in PREDS])
        V.to_csv(f"{OUT}/verdicts.csv", index=False)
        say(V.to_string(index=False))
        return
    Q = question_table(SEED, "test")
    meths = load_methods(TAG, SEED, "test")
    check(Fd, DEF_LAM, "test", Q, meths["base"], None)
    if sel["lam"] != DEF_LAM:
        check(Fs, sel["lam"], "test", Q, meths["base"], Fd.m_noise)
    DEF, SEL, MIND, MINS = "FOCUS_def", "FOCUS_sel", f"FOCUSmin_l{DEF_LAM:.1f}", f"FOCUSmin_l{sel['lam']:.1f}"
    new = {DEF: focus_score(Fd, DEF_ALPHA), SEL: focus_score(Fs, sel["alpha"]), MIND: Fd.min_m, MINS: Fs.min_m}
    refs = {m: meths[m] for m in ("base", "DAB(a=0.5)", "M2", MEAN, B) if m in meths}
    T = Q.join(pd.DataFrame({**refs, **new}), how="left")
    cols = list(refs) + list(dict.fromkeys([DEF, SEL, MIND, MINS]))
    say(f"설정: 논문 기본값 λ={DEF_LAM} α={DEF_ALPHA} | 선택 λ*={sel['lam']} α*={sel['alpha']:+.2f} (val AUROC {sel['val_auc']:.4f}, "
        f"기본값 {sel['default']['val_auc']:.4f}, val 바닐라 {sel['val_base_auc']:.4f}) | 재추출 {nb}회")

    rng = np.random.default_rng(0)
    auc_rows, diff_rows, acc_rows = [], [], []
    for fam in FAMS:
        for nlab, d in _cells(T[T.family == fam]):
            keep = [c for c in cols if d[c].notna().all()]
            point, BB = boot(fam, d.reset_index(), keep, nb, rng)
            for c in keep:
                a, lo, hi = ci_of(point, BB, c)
                auc_rows.append(dict(family=fam, N=nlab, method=c, auc=a, lo=lo, hi=hi))
                for ref in REFS:
                    if ref in keep and c != ref:
                        df_, dlo, dhi, p = diff_of(point, BB, c, ref)
                        diff_rows.append(dict(family=fam, N=nlab, method=c, ref=ref, diff=df_, lo=dlo, hi=dhi, p=p))
        d = T[T.family == fam]
        for c in [c for c in cols if d[c].notna().all()]:
            pred = d[c] > 0
            acc_rows.append(dict(family=fam, method=c, acc=float((pred == d.yes).mean()), yes_rate=float(pred.mean()),
                                 hit=float(pred[d.yes].mean()), false_yes=float(pred[~d.yes].mean())))
    A, Df, ACC = map(pd.DataFrame, (auc_rows, diff_rows, acc_rows))

    Fa = T[T.family == "forall"].reset_index()
    keep = [c for c in cols if Fa[c].notna().all()]
    yes, no = Fa[Fa.qtype == "forall_yes"].set_index("pair_id"), Fa[Fa.qtype == "forall_no"].set_index("pair_id")
    D = pd.DataFrame({c: yes[c] - no.loc[yes.index, c] for c in keep})
    D["N"] = yes.N
    D = D.reset_index()
    point, G = gamma_boot(D, keep, nb, np.random.default_rng(0))
    Gm = pd.DataFrame([dict(method=c, gamma=point[c], lo=float(np.percentile(G[c], 2.5)), hi=float(np.percentile(G[c], 97.5)),
                            **{f"delta_N{n}": float(D[D.N == n][c].mean()) for n in NS}) for c in keep])
    Gd = pd.DataFrame([dict(method=c, ref=ref, diff=point[c] - point[ref], lo=float(np.percentile(G[c] - G[ref], 2.5)),
                            hi=float(np.percentile(G[c] - G[ref], 97.5))) for c in keep for ref in REFS if ref in keep and c != ref])
    for nm, t in (("auc", A), ("diff", Df), ("gamma", Gm), ("gamma_diff", Gd), ("acc", ACC)):
        t.to_csv(f"{OUT}/{nm}.csv", index=False)

    # ---- 판정 (기준: docs/focus_baseline.md 7절)
    def a_of(m, N="all", fam="forall"):
        return float(A[(A.family == fam) & (A.N == N) & (A.method == m)].auc.iloc[0])

    def d_of(m, ref, fam="forall"):
        return Df[(Df.family == fam) & (Df.N == "all") & (Df.method == m) & (Df.ref == ref)].iloc[0]

    def ok(x):
        return "맞음" if x else "틀림"

    V = []
    x = d_of(DEF, "base")
    V.append(dict(pred="P224", verdict=ok(x["diff"] < 0.02),
                  detail=f"FOCUS 기본값 − 바닐라 {x['diff']:+.4f} [{x.lo:+.4f}, {x.hi:+.4f}] (기준 < +.02)"))
    x = d_of(SEL, "base")
    V.append(dict(pred="P225", verdict=ok(x["diff"] < 0.05),
                  detail=f"FOCUS 선택값 − 바닐라 {x['diff']:+.4f} [{x.lo:+.4f}, {x.hi:+.4f}] (기준 < +.05)"))
    a2, a8 = a_of(SEL, "2"), a_of(SEL, "8")
    V.append(dict(pred="P226", verdict=ok(a2 - a8 >= 0.10), detail=f"FOCUS 선택값 AUROC N=2 {a2:.4f} → N=8 {a8:.4f}, 하락 {a2 - a8:.4f} (기준 ≥ .10)"))
    if B in keep:
        x = d_of(SEL, B)
        V.append(dict(pred="P227", verdict=ok(-x["diff"] >= 0.10 and x.hi < 0),
                      detail=f"b − FOCUS 선택값 {-x['diff']:+.4f} [{-x.hi:+.4f}, {-x.lo:+.4f}] (기준 ≥ +.10, CI 하한 > 0)"))
    else:
        V.append(dict(pred="P227", verdict="결과 없음", detail="b 의 test 결과 파일이 없다"))
    gp = f"{OUT}/val_grid.csv"
    if os.path.exists(gp):
        g = pd.read_csv(gp)
        g = g[np.isclose(g.lam, 1.0) & (g["rule"] == "min")].iloc[0]
        v = [float(g[f"auc_N{n}"]) for n in (4, 6, 8)]
        V.append(dict(pred="P228", verdict=ok(max(v) <= 0.60), detail="val λ=1.0 min 집계 AUROC N=4·6·8 " + " / ".join(f"{t:.4f}" for t in v) + " (기준 각각 ≤ .60)"))
    else:
        V.append(dict(pred="P228", verdict="결과 없음", detail="val_grid.csv 가 없다"))
    am, ap = a_of(MIND), a_of(DEF)
    V.append(dict(pred="P229", verdict=ok(am >= ap), detail=f"test λ={DEF_LAM} min 집계 {am:.4f} 대 논문 집계(α {DEF_ALPHA}) {ap:.4f} (기준 min ≥ 논문 집계)"))
    V = pd.DataFrame(V)
    V.to_csv(f"{OUT}/verdicts.csv", index=False)

    for fam in FAMS:
        say(f"\n== test {fam} AUROC (95% CI)")
        w = A[A.family == fam].copy()
        w["v"] = [f"{r.auc:.3f} [{r.lo:.3f}, {r.hi:.3f}]" if r.N == "all" else f"{r.auc:.3f}" for r in w.itertuples()]
        say(w.pivot_table(index="method", columns="N", values="v", aggfunc="first", sort=False)[["all"] + [str(n) for n in NS]].to_string())
    say("\n== test ∀ AUROC 의 짝지은 차이 (N 전체, 방법 − 기준)")
    say(Df[(Df.family == "forall") & (Df.N == "all") & Df.method.str.startswith("FOCUS")].round(4).to_string(index=False))
    say("\n== test ∃ AUROC 의 짝지은 차이 (N 전체, 방법 − 기준)")
    say(Df[(Df.family == "exists") & (Df.N == "all") & Df.method.str.startswith("FOCUS")].round(4).to_string(index=False))
    say("\n== 경험적 희석 지수 γ (∀, 최소 쌍. 논문 집계는 logit N개의 합이라 눈금이 N 에 따라 다르다)")
    say(Gm.round(3).to_string(index=False))
    say("\n== 임계값 0")
    say(ACC.round(4).to_string(index=False))
    say("\n== 판정")
    for r in V.itertuples():
        say(f"{r.pred}: {r.verdict} — {r.detail}")
    open(f"{OUT}/report.txt", "w", encoding="utf-8").write("\n".join(LINES) + "\n")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "select":
        select()
    elif mode == "report":
        report(int(sys.argv[2]) if len(sys.argv) > 2 else 2000)
    else:
        sys.exit(__doc__)
