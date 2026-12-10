"""통제 학생 확장 판정 (docs/b_controls_ext.md): 3B·InternVL3 seed 1 test 에 CE SFT·M1-Min 학생을 더한다.
python scripts/ctrl_ext.py <out_dir> [nb]   (레포 루트에서 실행)
- ∀/∃ AUC (N 전체 + N별) 와 95% CI, 짝지은 차이. 재추출은 scripts/judge_controls.py 와 같다 (src.dab_eval.boot: ∀ 는 최소 쌍 단위)
- 경험적 희석 지수 γ: 최소 쌍의 Δ = m(정답 Yes) − m(정답 No), N별 평균의 log–log 기울기. CI 는 N 안에서 최소 쌍 재추출
  방법 사이의 γ 차이는 같은 재추출 표본으로 계산한다 (짝지은 차이). 클래스 단위 재추출은 참고용이다
- 임계값 0 정확도, 거짓 Yes
- 사전 예측 P197–P202 판정 (기준은 docs/b_controls_ext.md 5절. 이 파일은 실행 전에 커밋한다)
새 학생 파일이 아직 없으면 있는 방법만 계산하고 판정은 "결과 없음" 으로 둔다.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from src.dab_eval import FAMS, _cells, boot, ci_of, diff_of, load_methods, question_table  # noqa: E402

TAGS = {"qwen3b": "Qwen2.5-VL-3B", "internvl8b": "InternVL3-8B", "qwen7b": "Qwen2.5-VL-7B (기존 결과, 참고)"}
NEW = ("qwen3b", "internvl8b")                       # 이번에 더하는 모델
SEED, SPLIT, NS = 1, "test", (2, 4, 6, 8)
B, MEAN, M1MIN, CE = "B[both]", "B[both_m2mean]", "B[both_m1min]", "B[ce]"
REFS = (B, "base", MEAN, CE)                         # 짝지은 차이의 기준
out_dir = sys.argv[1]
nb = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
os.makedirs(out_dir, exist_ok=True)


def gamma_of(mu):
    return float(-np.polyfit(np.log(NS), np.log(np.maximum(mu, 1e-6)), 1)[0])


def gamma_boot(D, cols, unit, rng):
    """D: 최소 쌍 표 (pair_id, cls, N, 방법별 Δ). 반환 (점추정 dict, 재추출 배열 dict). 모든 방법이 같은 표본을 쓴다."""
    byN = [D[D.N == n].reset_index(drop=True) for n in NS]
    point = {c: gamma_of(np.array([d[c].mean() for d in byN])) for c in cols}
    G = {c: np.empty(nb) for c in cols}
    groups = [[np.flatnonzero(d.cls.to_numpy() == k) for k in sorted(d.cls.unique())] for d in byN] if unit == "cls" else None
    for b in range(nb):
        ix = []
        for j, d in enumerate(byN):
            if unit == "cls":
                pick = rng.integers(0, len(groups[j]), len(groups[j]))
                ix.append(np.concatenate([groups[j][k] for k in pick]))
            else:
                ix.append(rng.integers(0, len(d), len(d)))
        for c in cols:
            G[c][b] = gamma_of(np.array([d[c].to_numpy()[i].mean() for d, i in zip(byN, ix)]))
    return point, G


auc_rows, diff_rows, g_rows, gd_rows, acc_rows = [], [], [], [], []
for tag, name in TAGS.items():
    rng = np.random.default_rng(0)
    Q = question_table(SEED, SPLIT)
    meths = load_methods(tag, SEED, SPLIT)
    keep = [m for m in meths if m in ("base", "M2", "M1") or m.startswith("B[")]
    T = Q.join(pd.DataFrame({m: meths[m] for m in keep}), how="left")
    n_rows = {m: int(T[m].notna().sum()) for m in keep}
    print(f"\n##### {name} ({tag}): 방법과 문항 수 {n_rows}", flush=True)
    keep = [m for m in keep if T[m].notna().all()]   # 1,600문항이 모두 있는 방법만 쓴다

    for fam in FAMS:
        for nlab, d in _cells(T[T.family == fam]):
            point, BB = boot(fam, d.reset_index(), keep, nb, rng)
            for c in keep:
                a, lo, hi = ci_of(point, BB, c)
                auc_rows.append(dict(tag=tag, family=fam, N=nlab, method=c, auc=a, lo=lo, hi=hi))
                for ref in REFS:
                    if ref in keep and c != ref:
                        df_, dlo, dhi, p = diff_of(point, BB, c, ref)
                        diff_rows.append(dict(tag=tag, family=fam, N=nlab, method=c, ref=ref, diff=df_, lo=dlo, hi=dhi, p=p))

    F = T[T.family == "forall"].reset_index()
    yes = F[F.qtype == "forall_yes"].set_index("pair_id")
    no = F[F.qtype == "forall_no"].set_index("pair_id")
    D = pd.DataFrame({c: yes[c] - no.loc[yes.index, c] for c in keep})
    D["N"], D["cls"] = yes.N, yes.cls
    D = D.reset_index()
    for unit in ("pair", "cls"):
        point, G = gamma_boot(D, keep, unit, np.random.default_rng(0))
        for c in keep:
            g_rows.append(dict(tag=tag, unit=unit, method=c, gamma=point[c], lo=float(np.percentile(G[c], 2.5)), hi=float(np.percentile(G[c], 97.5)),
                               **{f"delta_N{n}": float(D[D.N == n][c].mean()) for n in NS}))
            for ref in REFS:
                if ref in keep and c != ref:
                    dd = G[c] - G[ref]
                    gd_rows.append(dict(tag=tag, unit=unit, method=c, ref=ref, diff=point[c] - point[ref],
                                        lo=float(np.percentile(dd, 2.5)), hi=float(np.percentile(dd, 97.5))))

    for c in keep:
        for fam in FAMS:
            d = T[T.family == fam]
            pred = d[c] > 0
            acc_rows.append(dict(tag=tag, method=c, family=fam, acc=float((pred == d.yes).mean()), yes_rate=float(pred.mean()),
                                 hit=float(pred[d.yes].mean()), false_yes=float(pred[~d.yes].mean())))

A, Df, Gm, Gd, ACC = map(pd.DataFrame, (auc_rows, diff_rows, g_rows, gd_rows, acc_rows))
for nm, t in (("auc", A), ("diff", Df), ("gamma", Gm), ("gamma_diff", Gd), ("acc", ACC)):
    t.to_csv(f"{out_dir}/{nm}.csv", index=False)


# ------------------------------------------------------------------ 판정 (기준: docs/b_controls_ext.md 5절)
def a_of(tag, fam, m):
    r = A[(A.tag == tag) & (A.family == fam) & (A.N == "all") & (A.method == m)]
    return float(r.auc.iloc[0]) if len(r) else None


def d_of(tag, m, ref):
    r = Df[(Df.tag == tag) & (Df.family == "forall") & (Df.N == "all") & (Df.method == m) & (Df.ref == ref)]
    return r.iloc[0] if len(r) else None


def gd_of(tag, m, ref):
    r = Gd[(Gd.tag == tag) & (Gd.unit == "pair") & (Gd.method == m) & (Gd.ref == ref)]
    return r.iloc[0] if len(r) else None


have = all(a_of(t, "forall", m) is not None for t in NEW for m in (M1MIN, CE))
V = []
if not have:
    V = [dict(pred=f"P{k}", verdict="결과 없음", detail="새 학생 파일이 아직 없다") for k in range(197, 203)]
else:
    x = {t: d_of(t, M1MIN, B) for t in NEW}
    V.append(dict(pred="P197", verdict="맞음" if all(x[t].lo > 0 for t in NEW) else "틀림",
                  detail=" / ".join(f"{t} M1-Min − b {x[t]['diff']:+.4f} [{x[t].lo:+.4f}, {x[t].hi:+.4f}]" for t in NEW)))
    y = {t: d_of(t, CE, B) for t in NEW}
    V.append(dict(pred="P198", verdict="맞음" if all(y[t].lo > 0 for t in NEW) else "틀림",
                  detail=" / ".join(f"{t} CE − b {y[t]['diff']:+.4f} [{y[t].lo:+.4f}, {y[t].hi:+.4f}]" for t in NEW)))
    z = {t: d_of(t, M1MIN, CE) for t in NEW}
    V.append(dict(pred="P199", verdict="맞음" if all(abs(z[t]["diff"]) <= 0.02 for t in NEW) else "틀림",
                  detail=" / ".join(f"{t} M1-Min − CE {z[t]['diff']:+.4f} [{z[t].lo:+.4f}, {z[t].hi:+.4f}]" for t in NEW)))
    g = {(t, m): gd_of(t, m, MEAN) for t in NEW for m in (M1MIN, CE)}
    V.append(dict(pred="P200", verdict="맞음" if all(v.hi < 0 for v in g.values()) else "틀림",
                  detail=" / ".join(f"{t} γ({m}) − γ(M2-Mean) {v['diff']:+.3f} [{v.lo:+.3f}, {v.hi:+.3f}]" for (t, m), v in g.items())))
    e = {(t, m): a_of(t, "exists", m) - a_of(t, "exists", "base") for t in NEW for m in (M1MIN, CE)}
    V.append(dict(pred="P201", verdict="맞음" if all(v >= -0.01 for v in e.values()) else "틀림",
                  detail=" / ".join(f"{t} ∃ {m} − 바닐라 {v:+.4f}" for (t, m), v in e.items())))
    V.append(dict(pred="P202", verdict="맞음" if x["qwen3b"]["diff"] > x["internvl8b"]["diff"] else "틀림",
                  detail=f"M1-Min − b: 3B {x['qwen3b']['diff']:+.4f}, InternVL3 {x['internvl8b']['diff']:+.4f}"))
V = pd.DataFrame(V)
V.to_csv(f"{out_dir}/verdict.csv", index=False)

pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 200)
with open(f"{out_dir}/report.txt", "w") as f:
    def say(*a):
        print(*a, flush=True)
        print(*a, file=f)
    say(f"통제 학생 확장 (seed {SEED}, {SPLIT}, 재추출 {nb}회). 방법 이름: base = 바닐라, M1 = 사진별 분해 기준선, M2 = b 의 선생님")
    for tag, name in TAGS.items():
        say(f"\n================ {name}")
        say("[∀/∃ AUC, N 전체]")
        say(A[(A.tag == tag) & (A.N == "all")].pivot(index="method", columns="family", values=["auc", "lo", "hi"]).round(4).to_string())
        say("[∀ AUC, N별]")
        say(A[(A.tag == tag) & (A.family == "forall") & (A.N != "all")].pivot(index="method", columns="N", values="auc").round(4).to_string())
        say("[∀ AUC 짝지은 차이, N 전체]")
        say(Df[(Df.tag == tag) & (Df.family == "forall") & (Df.N == "all")].drop(columns=["tag", "family", "N"]).round(4).to_string(index=False))
        say("[경험적 희석 지수 γ (최소 쌍 단위 재추출)]")
        say(Gm[(Gm.tag == tag) & (Gm.unit == "pair")].drop(columns=["tag", "unit"]).round(4).to_string(index=False))
        say("[γ 차이 (최소 쌍 단위 / 클래스 단위)]")
        say(Gd[Gd.tag == tag].drop(columns=["tag"]).round(4).to_string(index=False))
        say("[임계값 0]")
        say(ACC[ACC.tag == tag].drop(columns=["tag"]).round(4).to_string(index=False))
    say("\n================ 사전 예측 판정 (P197–P202)")
    say(V.to_string(index=False))
