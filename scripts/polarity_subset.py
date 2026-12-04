"""COCO 극성 2×2 를 클래스 부분집합으로 다시 계산 (docs/openimages_check.md 의 비교 기준). CPU, 레포 루트에서:

    python scripts/polarity_subset.py [--classes person car …] [--nb 2000] [--out results/polarity/analysis_subset12]

기존 결과 파일만 쓴다 (scripts/polarity_analysis.py 의 load_subject·analyze 를 그대로 부르고 클래스만 거른다).
더하는 지표 (Open Images 분석에서도 같은 정의를 쓴다)
  - 단일 사진: 문항에 쓰인 (클래스, 사진) 의 AUC, 정확도, 거짓 양성률 (없는데 Yes), 거짓 음성률 (있는데 No). 임계값 0.
  - 사진별 집계 (m1): 사진을 따로 물은 점수 s 를 문항마다 합친 값. 규칙에 맞는 집계는 All = min(s), NotAll = −min(s), Any = max(s), None = −max(s).
    평균 집계는 All·Any = mean(s), NotAll·None = −mean(s). 각각의 AUC (N 별) 와 최소 쌍 γ.
  - 바닐라와 사진별 집계의 비교: AUC 하락폭 (N=2 − N=8) 과 γ 를 나란히, γ 차이 (바닐라 − 규칙에 맞는 집계) 는 쌍 재추출 CI.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from polarity_analysis import NAMES, NS, analyze, gamma, load_subject, pattern  # noqa: E402
from src.bench_mih import auc  # noqa: E402

OI12 = ["person", "car", "airplane", "boat", "dog", "horse", "motorcycle", "train", "cat", "laptop", "tv", "bus"]
MAINF = ("all", "notall_a", "any", "none_a")
RULE = {"all": ("min", 1), "notall_a": ("min", -1), "any": ("max", 1), "none_a": ("max", -1)}
NAMES = dict(NAMES, gemma4="Gemma 4 12B", idefics3="Idefics3-8B")


def keys_of(D: pd.DataFrame) -> list[list[str]]:
    return [[f"{c.replace(' ', '_')}|{i}" for i in ids] for c, ids in zip(D.cls, D.image_ids)]


def add_m1(D: pd.DataFrame, ev: pd.Series) -> pd.DataFrame:
    """본 칸 문항에 사진별 집계 점수 (m1_rule, m1_mean) 를 붙인다. 부정 술어는 부호를 뒤집어 '정답 Yes 쪽이 큰 점수'로 맞춘다."""
    D = D[D.qform.isin(MAINF) & (D.role == "main")].copy()
    E = [ev.reindex(k).to_numpy(float) for k in keys_of(D)]
    ok = np.array([not np.isnan(e).any() for e in E])
    D, E = D[ok].copy(), [e for e, o in zip(E, ok) if o]
    agg = {"min": np.array([e.min() for e in E]), "max": np.array([e.max() for e in E]), "mean": np.array([e.mean() for e in E])}
    how = D.qform.map(lambda q: RULE[q][0]).to_numpy()
    sign = D.qform.map(lambda q: RULE[q][1]).to_numpy()
    D["m1_rule"] = np.where(how == "min", agg["min"], agg["max"]) * sign
    D["m1_mean"] = agg["mean"] * sign
    return D


def by_cell(D: pd.DataFrame, col: str) -> pd.DataFrame:
    """칸별: AUC (seed 평균) 전체·N 별, 최소 쌍 Δ 의 γ."""
    rows = []
    for qf in MAINF:
        c = D[D.qform == qf]
        if c.empty:
            continue
        a = {n: c[c.N == n].groupby("seed").apply(lambda d: auc(d[col], d.yes), include_groups=False).mean() for n in NS}
        P = c.pivot_table(index=["seed", "pol_pair", "N"], columns="yes", values=col).dropna()
        dl = (P[True] - P[False]).reset_index(name="delta")
        g = gamma({n: dl[dl.N == n].delta.to_numpy() for n in NS})
        rows.append(dict(qform=qf, auc=c.groupby("seed").apply(lambda d: auc(d[col], d.yes), include_groups=False).mean(),
                         **{f"auc_N{n}": a[n] for n in NS}, drop=a[2] - a[8], gamma=g))
    return pd.DataFrame(rows).set_index("qform")


def gamma_diff(D: pd.DataFrame, a: str, b: str, nb: int, rng) -> dict[str, tuple[float, float, float]]:
    """칸별 γ(a) − γ(b), 같은 최소 쌍을 다시 뽑는다."""
    out = {}
    for qf in MAINF:
        c = D[D.qform == qf]
        Pa = c.pivot_table(index=["seed", "pol_pair", "N"], columns="yes", values=a).dropna()
        Pb = c.pivot_table(index=["seed", "pol_pair", "N"], columns="yes", values=b).dropna().loc[Pa.index]
        da, db, N = (Pa[True] - Pa[False]).to_numpy(), (Pb[True] - Pb[False]).to_numpy(), Pa.index.get_level_values("N").to_numpy()
        ix = {n: np.flatnonzero(N == n) for n in NS}

        def diff(sel):
            return gamma({n: da[sel[n]] for n in NS}) - gamma({n: db[sel[n]] for n in NS})
        pt = diff(ix)
        bs = np.array([diff({n: rng.choice(v, len(v)) for n, v in ix.items()}) for _ in range(nb)])
        bs = bs[~np.isnan(bs)]
        out[qf] = (pt, *(np.percentile(bs, [2.5, 97.5]) if len(bs) > 0.9 * nb else (np.nan, np.nan)))
    return out


def single_stats(S: pd.DataFrame, used: set) -> dict:
    s = S[S.index.isin(used)]
    pres, m = s.present.astype(bool).to_numpy(), s.m.to_numpy(float)
    return dict(n=len(s), n_present=int(pres.sum()), auc=auc(m, pres), acc=float(((m > 0) == pres).mean()),
                fpr=float((m[~pres] > 0).mean()), fnr=float((m[pres] <= 0).mean()),
                margin=float(m[pres].mean() - m[~pres].mean()))


def run(a, say):
    rng = np.random.default_rng(0)
    subjects = [(t, None, a.seeds) for t in a.models] + [(*s.split(":"), [1]) for s in a.students if s] + [(t, None, [1]) for t in a.extra]
    out_rows = []
    for tag, stu, seeds in subjects:
        parts = [load_subject(S, tag, stu, a.raw, a.base_raw, with_aux=False) for S in seeds]
        if any(p is None for p in parts):
            say(f"\n[{tag}{':' + stu if stu else ''}] 결과 파일 없음 -> 건너뜀")
            continue
        D = pd.concat(parts, ignore_index=True)
        singles = pd.concat([pd.read_csv(f"{a.base_raw}/m1/coco2017_s{S}_m1_single_test_{tag}.csv").drop_duplicates("key").set_index("key")
                             for S in seeds])
        singles = singles[~singles.index.duplicated()]
        ev = singles["m"]
        for label, classes in (("20개 클래스", None), (f"{len(a.classes)}개 클래스", a.classes)):
            d = D if classes is None else D[D.cls.isin(classes)]
            R, _ = analyze(d, ev, a.nb, rng)
            name = f"{NAMES.get(tag, tag)}{' · ' + NAMES.get(stu, stu) if stu else ''}"
            say(f"\n######## {name} · {label} (seed {seeds}, 문항 {len(d):,})")
            show = ["칸", "auc", "auc_N2", "auc_N8", "gamma", "gamma_lo", "gamma_hi", "판정", "극단대조_auc", "beta_norm", "acc0", "yes_ratio"]
            say(R.loc[[q for q in MAINF if q in R.index], show].round(3).to_string())
            say("패턴:", pattern(R))
            for qf in MAINF:
                if qf in R.index:
                    out_rows.append(dict(대상=name, 범위=label, **R.loc[qf, show + ["delta_N2", "delta_N8"]].to_dict(), qform=qf))
            if stu:
                continue        # 학생의 사진별 증거는 바닐라의 것이라 아래는 바닐라에서만 낸다
            used = {k for ks in keys_of(d[d.qform.isin(MAINF) & (d.role == "main")]) for k in ks}
            st = single_stats(singles, used)
            say(f"단일 사진 ({st['n']:,}개, 있음 {st['n_present']:,}): AUC {st['auc']:.4f}, 정확도 {st['acc']:.3f}, 거짓 양성률 {st['fpr']:.3f}, "
                f"거짓 음성률 {st['fnr']:.3f}, 있음 − 없음 점수 차 {st['margin']:.2f}")
            M = add_m1(d, ev)
            T = pd.concat({"바닐라": by_cell(M, "m"), "사진별 집계 (규칙에 맞게)": by_cell(M, "m1_rule"), "사진별 집계 (평균)": by_cell(M, "m1_mean")})
            say(T[["auc", "auc_N2", "auc_N8", "drop", "gamma"]].round(3).to_string())
            gd = gamma_diff(M, "m", "m1_rule", a.nb, rng)
            say("γ(바닐라) − γ(규칙에 맞는 사진별 집계) [쌍 재추출 95% CI]: " +
                ", ".join(f"{q} {v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]" for q, v in gd.items()))
    return pd.DataFrame(out_rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--classes", nargs="+", default=OI12)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--models", nargs="*", default=["qwen7b", "internvl8b"])
    ap.add_argument("--students", nargs="*", default=["qwen7b:both", "qwen7b:both_m2mean"])
    ap.add_argument("--extra", nargs="*", default=["gemma4"], help="seed 1 만 있는 모델")
    ap.add_argument("--raw", default="results/polarity/raw")
    ap.add_argument("--base_raw", default="results/coco2017_custom/raw")
    ap.add_argument("--out", default=os.environ.get("OUT", "results/polarity/analysis_subset12"))
    ap.add_argument("--nb", type=int, default=2000)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    pd.set_option("display.width", 250)
    L: list[str] = []

    def say(*x):
        s = " ".join(str(v) for v in x)
        print(s)
        L.append(s)

    say(f"COCO 극성 2×2, 클래스 부분집합: {a.classes}")
    T = run(a, say)
    T.to_csv(f"{a.out}/cells.csv", index=False)
    Path(a.out, "report.txt").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
