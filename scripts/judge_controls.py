"""b 대조군 1차 판정 (docs/b_controls.md 4·10·11절). 11절의 숫자를 낸 스크립트 그대로.
python scripts/judge_controls.py <out_dir> [nb]   (레포 루트에서 실행)
- ∀/∃ AUC (N 전체 + N별) 와 95% CI, b(B[both]) 및 바닐라 대비 짝지은 차이 (같은 bootstrap 표본)
- 정규화 β (dab_eval.beta_table, 증거 = M1 단일 사진 m)
- 임계값 0 정확도 / Yes 비율
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from src.dab_eval import FAMS, _cells, beta_table, boot, ci_of, diff_of, load_methods, question_table  # noqa: E402

TAG, SEED, SPLIT = "qwen7b", 1, "test"
out_dir = sys.argv[1]
nb = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
os.makedirs(out_dir, exist_ok=True)
rng = np.random.default_rng(0)

Q = question_table(SEED, SPLIT)
meths = load_methods(TAG, SEED, SPLIT)
keep = [m for m in meths if m in ("base", "M2", "M1") or m.startswith("B[")]
T = Q.join(pd.DataFrame({m: meths[m] for m in keep}), how="left")
print("방법:", keep, flush=True)

auc_rows, diff_rows = [], []
for fam in FAMS:
    for nlab, d in _cells(T[T.family == fam]):
        cols = [c for c in keep if d[c].notna().all()]
        point, B = boot(fam, d.reset_index(), cols, nb, rng)
        for c in cols:
            a, lo, hi = ci_of(point, B, c)
            auc_rows.append(dict(family=fam, N=nlab, method=c, auc=a, lo=lo, hi=hi))
            for ref in ("B[both]", "base"):
                if ref in cols and c != ref:
                    df_, dlo, dhi, p = diff_of(point, B, c, ref)
                    diff_rows.append(dict(family=fam, N=nlab, method=c, ref=ref, diff=df_, lo=dlo, hi=dhi, p=p))
A, D = pd.DataFrame(auc_rows), pd.DataFrame(diff_rows)

Bt = beta_table([TAG], [SEED], [SPLIT], nboot=200)
Bt = Bt[Bt.method.isin(keep)][["method", "family", "beta_norm", "beta_norm_lo", "beta_norm_hi", "r2_best"]]

acc = []
for c in keep:
    for fam in FAMS:
        d = T[(T.family == fam) & T[c].notna()]
        pred = d[c] > 0
        acc.append(dict(method=c, family=fam, acc=float((pred == d.yes).mean()), yes_rate=float(pred.mean()),
                        hit=float(pred[d.yes].mean()), false_yes=float(pred[~d.yes].mean())))
ACC = pd.DataFrame(acc)

A.to_csv(f"{out_dir}/auc.csv", index=False)
D.to_csv(f"{out_dir}/diff.csv", index=False)
Bt.to_csv(f"{out_dir}/beta.csv", index=False)
ACC.to_csv(f"{out_dir}/acc.csv", index=False)

pd.set_option("display.width", 200)
print("\n[∀/∃ AUC, N 전체]")
print(A[A.N == "all"].pivot(index="method", columns="family", values=["auc", "lo", "hi"]).round(3).to_string())
print("\n[짝지은 차이 vs b, N 전체]")
print(D[(D.N == "all") & (D.ref == "B[both]")].round(4).to_string(index=False))
print("\n[짝지은 차이 vs 바닐라, ∀, N 전체]")
print(D[(D.N == "all") & (D.ref == "base") & (D.family == "forall")].round(4).to_string(index=False))
print("\n[∀ AUC, N별]")
print(A[(A.family == "forall") & (A.N != "all")].pivot(index="method", columns="N", values="auc").round(3).to_string())
print("\n[정규화 β]")
print(Bt.round(2).to_string(index=False))
print("\n[임계값 0]")
print(ACC.round(3).to_string(index=False))
