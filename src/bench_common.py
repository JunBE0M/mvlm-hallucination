"""외부 벤치마크(NLVR2, Visual Haystacks, LIVE) 집계에 함께 쓰는 함수. CPU 전용.

결과 파일 이름 규칙 (logs/queue_gen.sh 의 <prefix>_* 단계와 맞춘다, prefix = nlvr2 | vhs | live)
  <prefix>_e1_<tag>.csv            바닐라
  <prefix>_m1_agg_<tag>.csv        사진별 판독을 규칙으로 합친 값 (m = 규칙, m_mean = 평균)
  <prefix>_dab_a<α>_<tag>.csv      DAB
  <prefix>_s<S>_B_<tag>_<L>.csv    학생 (체크포인트 이름 L)
지표·오류 분해·교정률은 src/bench_mih.py 와 같은 정의. 재추출은 묶음(cluster 열) 단위.
"""
from __future__ import annotations

import glob
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import bench_mih as BM

STUDENT_NAMES = BM.STUDENT_NAMES
ORDER = ["바닐라", "DAB α=0.1", "DAB α=0.5", "m1-평균", "m1-규칙", *STUDENT_NAMES.values()]
REFS = ("바닐라", "M1-Min 학생")


def _rd(p) -> pd.DataFrame:
    return pd.read_csv(p).drop_duplicates("qid").set_index("qid")


def find_methods(raw: str, tag: str, prefix: str, extra: dict | None = None) -> dict[str, pd.Series]:
    """raw 폴더의 결과 파일 -> {방법 이름: qid 별 점수}. extra 로 계산한 방법(예: 사진별 분해)을 더할 수 있다."""
    M = {}
    p = Path(raw) / f"{prefix}_e1_{tag}.csv"
    if p.exists():
        M["바닐라"] = _rd(p)["m"].astype(float)
    p = Path(raw) / f"{prefix}_m1_agg_{tag}.csv"
    if p.exists():
        A = _rd(p)
        M["m1-평균"], M["m1-규칙"] = A["m_mean"].astype(float), A["m"].astype(float)
    for p in sorted(glob.glob(f"{raw}/{prefix}_dab_a*_{tag}.csv")):
        a = re.search(rf"{prefix}_dab_a([0-9.]+)_{re.escape(tag)}\.csv$", p)
        if a:
            M[f"DAB α={a.group(1)}"] = _rd(p)["m"].astype(float)
    for p in sorted(glob.glob(f"{raw}/{prefix}_s*_B_{tag}_*.csv")):
        a = re.search(rf"{prefix}_s(\d+)_B_{re.escape(tag)}_(.+)\.csv$", os.path.basename(p))
        if a:
            name = STUDENT_NAMES.get(a.group(2), a.group(2)) + ("" if a.group(1) == "1" else f" (seed {a.group(1)})")
            M[name] = _rd(p)["m"].astype(float)
    M.update(extra or {})
    key = lambda k: (ORDER.index(k.split(" (seed")[0]) if k.split(" (seed")[0] in ORDER else len(ORDER), k)  # noqa: E731
    return dict(sorted(M.items(), key=lambda kv: key(kv[0])))


def cluster_resamples(clusters, nb: int, rng) -> list[np.ndarray]:
    """같은 묶음의 문항을 함께 다시 뽑는다."""
    codes, uniq = pd.factorize(pd.Series(clusters))
    idx = [np.flatnonzero(codes == c) for c in range(len(uniq))]
    return [np.concatenate([idx[c] for c in rng.integers(0, len(idx), len(idx))]) for _ in range(nb)]


def _ci(v):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) else (np.nan, np.nan)


def evaluate(Q: pd.DataFrame, M: dict, subset: str, nb: int, rng, m1_name: str = "m1-규칙") -> dict[str, pd.DataFrame]:
    """한 부분집합의 지표, 짝지은 차이, 정답별 분포, 오류 분해, 교정률. Q 는 qid index 와 answer·cluster 열."""
    yes = (Q.answer == "Yes").to_numpy()
    X = {}
    for k, s in M.items():
        x = s.reindex(Q.index).to_numpy(float)
        if np.isnan(x).any():
            print(f"  [경고] {subset}: {k} 결과에 없는 문항 {int(np.isnan(x).sum())}개 -> 뺌", file=sys.stderr)
            continue
        X[k] = x
    res = cluster_resamples(Q.cluster.to_numpy(), nb, rng)
    B = {k: [BM.metrics(x[i], yes[i]) for i in res] for k, x in X.items()}
    rows, drows, dist = [], [], []
    for k, x in X.items():
        pt = BM.metrics(x, yes)
        for mt in BM.METRICS:
            lo, hi = _ci([b[mt] for b in B[k]])
            rows.append(dict(subset=subset, method=k, metric=mt, value=pt[mt], lo=lo, hi=hi, n=len(x),
                             n_yes=int(yes.sum()), n_no=int((~yes).sum()), n_cluster=int(Q.cluster.nunique())))
        for ref in REFS:
            if ref in X and ref != k:
                pr = BM.metrics(X[ref], yes)
                for mt in ("auc", "acc", "bacc", "fy"):
                    lo, hi = _ci([b[mt] - r[mt] for b, r in zip(B[k], B[ref])])
                    drows.append(dict(subset=subset, method=k, ref=ref, metric=mt, diff=pt[mt] - pr[mt], lo=lo, hi=hi))
        for lab, msk in (("Yes", yes), ("No", ~yes)):
            q = np.percentile(x[msk], [25, 50, 75]) if msk.any() else [np.nan] * 3
            dist.append(dict(subset=subset, method=k, answer=lab, q25=q[0], q50=q[1], q75=q[2],
                             p_pos=float((x[msk] > 0).mean()) if msk.any() else np.nan))
    out = dict(metrics=pd.DataFrame(rows), diff=pd.DataFrame(drows), dist=pd.DataFrame(dist))
    if "바닐라" in X and m1_name in X:
        ok = {k: (x > 0) == yes for k, x in X.items()}
        cat = BM.error_categories(ok["바닐라"], ok[m1_name])
        out["errors"] = pd.DataFrame([dict(subset=subset, cat=c, desc=BM.ERR_CATS[c].replace("m1-min", m1_name),
                                           n=int((cat == c).sum()), n_yes=int(((cat == c) & yes).sum()),
                                           n_no=int(((cat == c) & ~yes).sum())) for c in BM.ERR_CATS])
        crow = []
        for k in X:
            if k == "바닐라":
                continue
            pt = BM.correction_rates(ok[k], cat, yes)
            bs = [BM.correction_rates(ok[k][i], cat[i], yes[i]) for i in res]
            for mt, v in pt.items():
                lo, hi = _ci([b[mt] for b in bs])
                crow.append(dict(subset=subset, method=k, metric=mt, value=v, lo=lo, hi=hi))
        out["correction"] = pd.DataFrame(crow)
    return out


def run_subsets(subsets: dict[str, pd.DataFrame], M: dict, nb: int, seed: int = 0) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    parts: dict[str, list] = {}
    for s, d in subsets.items():
        if len(d) == 0:
            continue
        for k, v in evaluate(d, M, s, nb, rng).items():
            parts.setdefault(k, []).append(v)
    return {k: pd.concat(v, ignore_index=True) for k, v in parts.items()}


def save(T: dict, out_dir: str, tag: str, title: str, names: list[str]) -> str:
    os.makedirs(out_dir, exist_ok=True)
    for k, v in T.items():
        v.to_csv(Path(out_dir) / f"{k}_{tag}.csv", index=False)
    txt = summarize(T, title, names)
    Path(out_dir, f"summary_{tag}.txt").write_text(txt, encoding="utf-8")
    return txt


def summarize(T: dict, title: str, names: list[str]) -> str:
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    L = [f"{title}. 임계값 0. 괄호는 95% CI (묶음 단위 재추출)"]
    Mt = T["metrics"]
    for s in Mt.subset.unique():
        d = Mt[Mt.subset == s]
        n = d.iloc[0]
        L.append(f"\n== {s} (문항 {n.n}: Yes {n.n_yes} / No {n.n_no}, 묶음 {n.n_cluster})")
        rows = []
        for k in names:
            e = d[d.method == k].set_index("metric")
            if e.empty:
                continue
            f = lambda mt: f"{e.loc[mt].value * 100:.1f} [{e.loc[mt].lo * 100:.1f}, {e.loc[mt].hi * 100:.1f}]"  # noqa: E731
            rows.append({"방법": k, "AUC": f"{e.loc['auc'].value:.3f} [{e.loc['auc'].lo:.3f}, {e.loc['auc'].hi:.3f}]",
                         "균형 정확도 %": f("bacc"), "거짓 Yes %": f("fy"), "적중 %": f("hit")})
        L.append(pd.DataFrame(rows).to_string(index=False))
    D = T.get("diff", pd.DataFrame())
    if len(D):
        D = D.copy()
        D["값"] = [f"{r.diff:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]" + ("*" if (r.lo > 0 or r.hi < 0) else "") for r in D.itertuples()]
        L.append("\n== 짝지은 차이 (방법 − 기준), * = CI 가 0 밖")
        L.append(D[D.metric.isin(["auc", "bacc"])].pivot_table(index=["ref", "method"], columns=["subset", "metric"],
                                                                 values="값", aggfunc="first").to_string())
    S = T["dist"].copy()
    S["값"] = [f"{r.q50:+.2f} ({r.p_pos * 100:.0f}%)" for r in S.itertuples()]
    L.append("\n== 정답별 점수 중앙값 (m > 0 비율)")
    L.append(S.pivot_table(index="method", columns=["subset", "answer"], values="값", aggfunc="first")
             .reindex([k for k in names if k in set(S.method)]).to_string())
    if "errors" in T:
        L.append("\n== 오류 분해 (바닐라 정오 × 사진별 분해 정오)")
        L.append(T["errors"].to_string(index=False))
        C = T["correction"].copy()
        C["값"] = [f"{r.value * 100:.1f} [{r.lo * 100:.1f}, {r.hi * 100:.1f}]" for r in C.itertuples()]
        for s in C.subset.unique():
            L.append(f"-- 교정률·손상률 (%), {s}")
            L.append(C[C.subset == s].pivot_table(index="method", columns="metric", values="값", aggfunc="first")
                     .reindex([k for k in names if k in set(C[C.subset == s].method)])
                     [["fix_B", "fix_B_no", "fix_B_yes", "fix_C", "damage"]].to_string())
    return "\n".join(L)
