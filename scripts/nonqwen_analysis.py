"""Qwen 계열이 아닌 모델의 기본 분석과 사전 예측 판정 (docs/nonqwen_models.md, P97–P100). CPU, 레포 루트에서:

    python scripts/nonqwen_analysis.py [--tags idefics3 gemma4] [--seeds 1 2 3] [--nb 2000]

입력: results/coco2017_custom/raw/vanilla/coco2017_s{S}_e1_test_{tag}.csv, raw/m1/coco2017_s{S}_m1_{single,agg}_test_{tag}.csv
지표: ∀·∃ AUC (N별, seed 평균), 최소 쌍의 γ (seed 합침, 쌍 재추출), m1 상한(사진별 판단의 min), 단일 사진 AUC, 정규화 β.
전제: 단일 사진 AUC 가 .97 미만인 모델은 해석에서 뺀다.
"""
from __future__ import annotations

import argparse
import ast
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from polarity_analysis import NS, fit_beta  # noqa: E402
from src.bench_mih import auc  # noqa: E402

NAMES = {"idefics3": "Idefics3-8B (Llama 3.1)", "gemma4": "Gemma 4 12B", "gemma4t140": "Gemma 4 12B (사진당 140토큰)"}
R = "results/coco2017_custom/raw"


def load(tag, S):
    p = f"{R}/vanilla/coco2017_s{S}_e1_test_{tag}.csv"
    if not os.path.exists(p):
        return None
    d = pd.read_csv(p).drop_duplicates("qid")
    d["seed"], d["yes"], d["family"] = S, d.answer == "Yes", d.qtype.str.split("_").str[0]
    return d


def gamma_of(groups) -> float:
    mu = np.array([groups[n].mean() for n in NS])
    return float("nan") if (mu <= 0).any() else float(-np.polyfit(np.log(NS), np.log(mu), 1)[0])


def analyze(tag, seeds, nb, rng) -> dict | None:
    parts = [load(tag, S) for S in seeds]
    if any(p is None for p in parts):
        return None
    D = pd.concat(parts, ignore_index=True)
    fa, ex = D[D.family == "forall"], D[D.family == "exists"]
    sm = lambda d: d.groupby("seed").apply(lambda g: auc(g.m, g.yes), include_groups=False).mean()  # noqa: E731
    out = dict(tag=tag, auc_forall=sm(fa), auc_exists=sm(ex), **{f"auc_N{n}": sm(fa[fa.N == n]) for n in NS},
               tokens=float(D.n_image_tokens.map(lambda s: np.mean(ast.literal_eval(s))).mean()), seq=float(D.n_input_tokens.mean()),
               acc0=float(((fa.m > 0) == fa.yes).mean()), yes_ratio=float((fa.m > 0).mean()))
    P = fa.pivot_table(index=["seed", "pair_id", "N"], columns="yes", values="m").dropna()
    dl = (P[True] - P[False]).reset_index(name="delta")
    groups = {n: dl[dl.N == n].delta.to_numpy() for n in NS}
    bs = np.array([gamma_of({n: rng.choice(v, len(v)) for n, v in groups.items()}) for _ in range(nb)])
    out.update(gamma=gamma_of(groups), gamma_lo=float(np.nanpercentile(bs, 2.5)), gamma_hi=float(np.nanpercentile(bs, 97.5)),
               **{f"delta_N{n}": float(groups[n].mean()) for n in NS})
    singles, aggs = [], []
    for S in seeds:
        ps, pa = f"{R}/m1/coco2017_s{S}_m1_single_test_{tag}.csv", f"{R}/m1/coco2017_s{S}_m1_agg_test_{tag}.csv"
        if os.path.exists(ps) and os.path.exists(pa):
            singles.append(pd.read_csv(ps).drop_duplicates("key").assign(seed=S))
            aggs.append(pd.read_csv(pa).drop_duplicates("qid").assign(seed=S))
    if singles:
        s1 = pd.concat(singles)
        out["single_auc"] = float(np.mean([auc(g.m, g.present.astype(bool)) for _, g in s1.groupby("seed")]))
        out["single_hit"] = float((s1[s1.present == 1].m > 0).mean())
        out["single_fy"] = float((s1[s1.present == 0].m > 0).mean())
        A = pd.concat(aggs)
        A["yes"] = A.answer == "Yes"
        af = A[A.qtype.str.startswith("forall")]
        out["m1_upper"] = float(af.groupby("seed").apply(lambda g: auc(g.m_min, g.yes), include_groups=False).mean())
        out["m1_mean"] = float(af.groupby("seed").apply(lambda g: auc(g.m_mean, g.yes), include_groups=False).mean())
        ev = s1.groupby("key").m.first()
        for fam, d in (("forall", fa), ("exists", ex)):
            keys = [[f"{c.replace(' ', '_')}|{i}" for i in ast.literal_eval(ids)] for c, ids in zip(d.cls, d.image_ids)]
            b = fit_beta(d.m.to_numpy(), [ev.loc[k].to_numpy(float) for k in keys], d.N.to_numpy())
            out[f"beta_{fam}"], out[f"r2_{fam}"] = b["beta_norm"], b["r2_best"]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tags", nargs="+", default=["idefics3", "gemma4"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--out", default=os.environ.get("OUT", "results/coco2017_custom/analysis/nonqwen"))
    ap.add_argument("--nb", type=int, default=2000)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(0)
    L: list[str] = []

    def say(*x):
        s = " ".join(str(v) for v in x)
        print(s)
        L.append(s)

    res = [r for r in (analyze(t, a.seeds, a.nb, rng) for t in a.tags) if r]
    extra = analyze("gemma4t140", [1], a.nb, rng)
    g1 = analyze("gemma4", [1], a.nb, rng)
    T = pd.DataFrame(res + [r for r in (g1, extra) if r])
    T.insert(0, "모델", [NAMES.get(t, t) for t in T.tag[: len(res)]] + ["Gemma 4 12B (seed 1, 280토큰)", NAMES["gemma4t140"] + " (seed 1)"][: len(T) - len(res)])
    T.to_csv(f"{a.out}/summary.csv", index=False)
    pd.set_option("display.width", 250)
    say(T.drop(columns=["tag"]).set_index("모델").round(3).T.to_string())
    ok = lambda b: "맞음" if b else "틀림"  # noqa: E731
    say(f"\n######## 사전 예측 판정 (모델 {len(res)}/{len(a.tags)}개)")
    if len(res) == len(a.tags):
        pre = {r["tag"]: r.get("single_auc", float("nan")) >= .97 for r in res}
        say("전제 (단일 사진 AUC ≥ .97):", {r["tag"]: round(r.get("single_auc", float("nan")), 4) for r in res}, "->", pre)
        say("P97 ∀ AUC(N=8) < ∀ AUC(N=2) − .10 이고 ∃ AUC ≥ .95 (두 모델 모두):",
            {r["tag"]: (round(r["auc_N2"] - r["auc_N8"], 3), round(r["auc_exists"], 3)) for r in res}, "->",
            ok(all(r["auc_N2"] - r["auc_N8"] >= .10 and r["auc_exists"] >= .95 for r in res)))
        say("P98 γ 의 CI 하한 > 0.5 (1개 이상):", {r["tag"]: f"{r['gamma']:.2f} [{r['gamma_lo']:.2f}, {r['gamma_hi']:.2f}]" for r in res}, "->",
            ok(sum(r["gamma_lo"] > .5 for r in res) >= 1))
        say("P99 m1 상한 ≥ .95 이고 바닐라보다 .10 이상 높음 (두 모델 모두):",
            {r["tag"]: (round(r["m1_upper"], 3), round(r["m1_upper"] - r["auc_forall"], 3)) for r in res}, "->",
            ok(all(r["m1_upper"] >= .95 and r["m1_upper"] - r["auc_forall"] >= .10 for r in res)))
        say("P100 ∀ 의 정규화 β < +1 이고 ∃ 의 정규화 β < −1 (두 모델 모두):",
            {r["tag"]: (round(r["beta_forall"], 2), round(r["beta_exists"], 2)) for r in res}, "->",
            ok(all(r["beta_forall"] < 1 and r["beta_exists"] < -1 for r in res)))
    Path(a.out, "report.txt").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
