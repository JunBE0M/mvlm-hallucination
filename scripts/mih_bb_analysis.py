"""MIHBench 다른 모델·seed (docs/mih_backbones.md, P75–P79). 레포 루트에서 실행.
칸 = 모델 3 × seed 3. 방법 = 바닐라(mih_e1, seed 무관), b(both), M2-Mean 학생(both_m2mean).
부분집합 official / label_consistent / single_cx. 정답별 층화 문항 재추출 2,000회 (짝지은 차이는 같은 재추출)."""
import sys, os
sys.path.insert(0, os.getcwd())
import numpy as np, pandas as pd
from pathlib import Path
from src.bench_mih import load_questions, metrics, strat_resamples, auc, SUBSETS

RAW = sys.argv[1] if len(sys.argv) > 1 else "results/mihbench/raw"
OUT = sys.argv[2] if len(sys.argv) > 2 else "results/mihbench/analysis/backbones"
NB = 2000
TAGS = {"qwen7b": "7B", "qwen3b": "3B", "internvl8b": "InternVL3"}
Q = load_questions("data/mih/existence.jsonl")
rd = lambda p: pd.read_csv(p).drop_duplicates("qid").set_index("qid")["m"].astype(float)

def ci(v):
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    return (np.percentile(v, 2.5), np.percentile(v, 97.5)) if len(v) else (np.nan, np.nan)

rows, drows, missing = [], [], []
rng = np.random.default_rng(0)
for tag, mname in TAGS.items():
    pv = Path(RAW) / f"mih_e1_{tag}.csv"
    for S in (1, 2, 3):
        files = {"바닐라": pv, "b": Path(RAW) / f"mih_s{S}_B_{tag}_both.csv",
                 "M2-Mean": Path(RAW) / f"mih_s{S}_B_{tag}_both_m2mean.csv"}
        miss = [k for k, p in files.items() if not p.exists()]
        if miss:
            missing.append(f"{mname} seed {S}: {miss}"); continue
        M = {k: rd(p) for k, p in files.items()}
        for sub in SUBSETS:
            d = Q if sub == "official" else Q[Q[sub].astype(bool)]
            yes = (d["answer"] == "Yes").to_numpy()
            X = {k: s.reindex(d.index).to_numpy(float) for k, s in M.items()}
            bad = {k: int(np.isnan(x).sum()) for k, x in X.items() if np.isnan(x).any()}
            if bad:
                missing.append(f"{mname} seed {S} {sub}: 결과 없는 문항 {bad}"); continue
            res = strat_resamples(yes, NB, rng)
            B = {k: np.array([[auc(x[i], yes[i]), metrics(x[i], yes[i])["fy"]] for i in res]) for k, x in X.items()}
            for k, x in X.items():
                pt = metrics(x, yes)
                lo, hi = ci(B[k][:, 0])
                rows.append(dict(model=mname, seed=S, subset=sub, method=k, n=len(x), auc=pt["auc"], auc_lo=lo, auc_hi=hi,
                                 fy=pt["fy"], hit=pt["hit"], bacc=pt["bacc"]))
            for a, r in (("b", "M2-Mean"), ("b", "바닐라"), ("M2-Mean", "바닐라")):
                pa, pr = metrics(X[a], yes), metrics(X[r], yes)
                lo, hi = ci(B[a][:, 0] - B[r][:, 0])
                flo, fhi = ci(B[a][:, 1] - B[r][:, 1])
                drows.append(dict(model=mname, seed=S, subset=sub, comp=f"{a} − {r}", d_auc=pa["auc"] - pr["auc"], lo=lo, hi=hi,
                                  d_fy=pa["fy"] - pr["fy"], fy_lo=flo, fy_hi=fhi))
R, D = pd.DataFrame(rows), pd.DataFrame(drows)
os.makedirs(OUT, exist_ok=True)
R.to_csv(f"{OUT}/metrics.csv", index=False); D.to_csv(f"{OUT}/diffs.csv", index=False)

L = []
say = lambda *a: L.append(" ".join(str(x) for x in a))
say("# MIHBench 다른 모델·seed 분석 (P75–P79)")
if missing:
    say("없는 칸:\n" + "\n".join(missing))
for sub in SUBSETS:
    say(f"\n## {sub}")
    say("| 모델 | seed | n | AUC 바닐라 | AUC M2-Mean | AUC b | b − M2-Mean [CI] | b − 바닐라 [CI] | M2-Mean − 바닐라 [CI] | 거짓 Yes % 바닐라 / M2-Mean / b |")
    say("|---|---|---|---|---|---|---|---|---|---|")
    for (m, S), g in R[R.subset == sub].groupby(["model", "seed"], sort=False):
        a = g.set_index("method")
        dd = D[(D.subset == sub) & (D.model == m) & (D.seed == S)].set_index("comp")
        f = lambda c: f"{dd.loc[c,'d_auc']:+.3f} [{dd.loc[c,'lo']:+.3f}, {dd.loc[c,'hi']:+.3f}]"
        say(f"| {m} | {S} | {int(a.loc['b','n'])} | {a.loc['바닐라','auc']:.3f} | {a.loc['M2-Mean','auc']:.3f} | {a.loc['b','auc']:.3f} | "
            f"{f('b − M2-Mean')} | {f('b − 바닐라')} | {f('M2-Mean − 바닐라')} | "
            f"{100*a.loc['바닐라','fy']:.1f} / {100*a.loc['M2-Mean','fy']:.1f} / {100*a.loc['b','fy']:.1f} |")

def count(sub, comp, cond):
    d = D[(D.subset == sub) & (D.comp == comp)]
    return int(cond(d).sum()), len(d)
say("\n## 판정")
k, n = count("single_cx", "b − M2-Mean", lambda d: d.lo > 0); say(f"P75 single_cx b > M2-Mean (CI 하한 > 0): {k}/{n} (기준 7 이상) ->", "맞음" if n == 9 and k >= 7 else ("틀림" if n == 9 else "칸 부족"))
k, n = count("label_consistent", "b − M2-Mean", lambda d: d.lo > 0); say(f"P76 label_consistent b > M2-Mean (CI 하한 > 0): {k}/{n} (기준 7 이상) ->", "맞음" if n == 9 and k >= 7 else ("틀림" if n == 9 else "칸 부족"))
k, n = count("single_cx", "b − 바닐라", lambda d: d.lo > 0); say(f"P77 single_cx b > 바닐라 (CI 하한 > 0): {k}/{n} (기준 8 이상) ->", "맞음" if n == 9 and k >= 8 else ("틀림" if n == 9 else "칸 부족"))
k, n = count("single_cx", "b − 바닐라", lambda d: d.d_fy > 0); say(f"P78 single_cx 거짓 Yes b > 바닐라: {k}/{n} (기준 7 이상) ->", "맞음" if n == 9 and k >= 7 else ("틀림" if n == 9 else "칸 부족"))
k, n = count("single_cx", "M2-Mean − 바닐라", lambda d: d.d_auc > 0); say(f"P79 single_cx M2-Mean > 바닐라 (점추정): {k}/{n} (기준 7 이상) ->", "맞음" if n == 9 and k >= 7 else ("틀림" if n == 9 else "칸 부족"))
say("\n## 거짓 Yes 차이 b − 바닐라 (single_cx, %p [CI])")
for _, r in D[(D.subset == "single_cx") & (D.comp == "b − 바닐라")].iterrows():
    say(f"{r.model} seed {r.seed}: {100*r.d_fy:+.1f} [{100*r.fy_lo:+.1f}, {100*r.fy_hi:+.1f}]")
txt = "\n".join(L)
Path(OUT, "report.txt").write_text(txt, encoding="utf-8")
print(txt)
