"""SoFA 기준선 분석과 사전 예측 P160–P164 판정 (docs/sofa_baseline.md 3–6절). CPU, 레포 루트에서:

    python scripts/sofa_analysis.py [--nb 2000]

입력:
  results/sofa/raw/sofa_s1_{val,test}_{tag}_sig{σ}.csv     (val σ .25–1, test σ 0–1)
  results/coco2017_custom/raw/vanilla/coco2017_s1_e1_{val,test}_{tag}.csv   (σ=0 val, test 재현 점검)
  results/coco2017_custom/raw/m1/coco2017_s1_m1_agg_test_{tag}.csv          (m1 상한)
  results/coco2017_custom/raw/b/coco2017_s1_B_e1_test_{tag}_both.csv       (b 학생 개선 폭)
출력: results/sofa/analysis/{sofa.txt, summary.csv}

결과를 보기 전에 정한 해석 (문서 4·6절이 정하지 않은 부분):
- 바닐라 = 같은 SoFA 코드의 σ=0 test 실행 (기존 바닐라 csv 와의 차이는 재현 점검으로 따로 보고).
- ∃ 위치 편향: exists_yes 의 "있음" 사진 자리를 floor(3·pos/N) 로 앞·가운데·뒤 1/3 로 나눈다. N = 6·8 합침, 임계값 0 정확도.
- P164 의 자리 구간은 2번 실험과 같은 strength_match.pos_bin (앞 = 0, 뒤 = N−1, 가운데 = 나머지).
  N=2 에는 가운데가 없으므로 가운데는 Δ(N=8) 을 Δ(N=4) 의 절반과 비교한다 (position_analysis 의 "가운데는 Δ(8)/Δ(4)" 와 같다).
"""
from __future__ import annotations

import argparse
import ast
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.bench_mih import auc  # noqa: E402
from strength_match import pos_bin  # noqa: E402

RAW, CR, OUT = "results/sofa/raw", "results/coco2017_custom/raw", "results/sofa/analysis"
TAGS = {"qwen7b": "Qwen2.5-VL-7B", "internvl8b": "InternVL3-8B"}
SIGS = ("0.00", "0.25", "0.50", "0.75", "1.00")
NS = (2, 4, 6, 8)


def verify_committed(doc="docs/sofa_baseline.md") -> str:
    log = subprocess.run(["git", "log", "-1", "--format=%h %ci", "--", doc], capture_output=True, text=True).stdout.strip()
    if not log:
        raise SystemExit(f"{doc} 가 커밋되지 않았다.")
    if "P16" in subprocess.run(["git", "diff", "HEAD", "--", doc], capture_output=True, text=True).stdout:
        raise SystemExit(f"{doc} 의 예측이 커밋 뒤 바뀌었다.")
    return log


def rd(p: str) -> pd.DataFrame:
    d = pd.read_csv(p).drop_duplicates("qid").reset_index(drop=True)
    d["yes"] = d.answer == "Yes"
    d["family"] = d.qtype.str.split("_").str[0]
    return d


def fa_auc(d: pd.DataFrame, N=None) -> float:
    f = d[d.family == "forall"]
    if N is not None:
        f = f[f.N == N]
    return float(auc(f.m, f.yes))


def deltas(d: pd.DataFrame) -> pd.DataFrame:
    fa = d[d.family == "forall"]
    P = fa.pivot_table(index=["pair_id", "N"], columns="yes", values="m").dropna()
    dl = (P[True] - P[False]).rename("delta").reset_index()
    no = fa[fa.qtype == "forall_no"].set_index("pair_id")
    dl["pos"] = no.absent_positions.map(lambda s: ast.literal_eval(s)[0] if isinstance(s, str) else s[0]).loc[dl.pair_id].to_numpy()
    dl["cls"] = no.cls.loc[dl.pair_id].to_numpy()
    dl["bin"] = [pos_bin(p, n) for p, n in zip(dl.pos, dl.N)]
    return dl


def gamma(dl: pd.DataFrame) -> float:
    mu = np.array([dl.delta[dl.N == n].mean() for n in NS])
    return float("nan") if (mu <= 0).any() else float(-np.polyfit(np.log(NS), np.log(mu), 1)[0])


def gamma_ci(dl: pd.DataFrame, nb: int, rng, by_class: bool) -> tuple[float, float]:
    bs = []
    if by_class:
        groups = [np.flatnonzero(dl.cls.to_numpy() == c) for c in dl.cls.unique()]
        for _ in range(nb):
            bs.append(gamma(dl.iloc[np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))])]))
    else:
        byN = [np.flatnonzero(dl.N.to_numpy() == n) for n in NS]
        for _ in range(nb):
            bs.append(gamma(dl.iloc[np.concatenate([rng.choice(v, len(v)) for v in byN])]))
    bs = np.array(bs)
    bs = bs[~np.isnan(bs)]
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def exists_position(d: pd.DataFrame) -> dict:
    e = d[(d.qtype == "exists_yes") & d.N.isin([6, 8])].copy()
    e["pos"] = e.present_positions.map(lambda s: ast.literal_eval(s)[0] if isinstance(s, str) else s[0])
    e["third"] = (3 * e.pos // e.N).map({0: "앞", 1: "가운데", 2: "뒤"})
    acc = e.groupby("third").apply(lambda g: float((g.m > 0).mean()), include_groups=False)
    mm = e.groupby("third").m.mean()
    return dict(**{f"exacc_{k}": acc[k] for k in ("앞", "가운데", "뒤")}, **{f"exm_{k}": mm[k] for k in ("앞", "가운데", "뒤")},
                spread=float(acc.max() - acc.min()))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nb", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    os.makedirs(OUT, exist_ok=True)
    lines = []

    def say(*x):
        s = " ".join(str(t) for t in x)
        print(s)
        lines.append(s)

    say(f"예측 문서 커밋: {verify_committed()}")
    rng = np.random.default_rng(a.seed)
    res, rows = {}, []
    for t, name in TAGS.items():
        say(f"\n######## {name}")
        # σ 선택 (val)
        val = {"0.00": rd(f"{CR}/vanilla/coco2017_s1_e1_val_{t}.csv")}
        val.update({s: rd(f"{RAW}/sofa_s1_val_{t}_sig{s}.csv") for s in SIGS[1:]})
        vauc = {s: fa_auc(d) for s, d in val.items()}
        best = max(vauc.values())
        star = min(s for s, v in vauc.items() if v == best)   # 동률이면 작은 σ
        say("val ∀ AUC:", {s: round(v, 4) for s, v in vauc.items()}, "-> σ* =", star)
        # 재현 점검 (σ=0 test 대 기존 바닐라 test)
        test = {s: rd(f"{RAW}/sofa_s1_test_{t}_sig{s}.csv") for s in SIGS}
        old = rd(f"{CR}/vanilla/coco2017_s1_e1_test_{t}.csv").set_index("qid").m
        dm = (test["0.00"].set_index("qid").m - old.loc[test["0.00"].qid].to_numpy()).abs()
        say(f"재현 점검 σ=0 test 대 기존 바닐라: 최대 |Δm| {dm.max():.4f}, 평균 {dm.mean():.4f} ->", "통과" if dm.max() < 1e-2 else "기준(1e-2) 초과")
        m1 = pd.read_csv(f"{CR}/m1/coco2017_s1_m1_agg_test_{t}.csv").drop_duplicates("qid")
        m1_8 = m1[m1.qtype.str.startswith("forall") & (m1.N == 8)]
        m1_up8 = float(auc(m1_8.m_min, m1_8.answer == "Yes"))
        b = rd(f"{CR}/b/coco2017_s1_B_e1_test_{t}_both.csv")
        for s, d in test.items():
            dl = deltas(d)
            r = dict(model=t, sigma=s, star=s == star, auc_forall=fa_auc(d), **{f"auc_N{n}": fa_auc(d, n) for n in NS},
                     auc_exists=float(auc(d[d.family == "exists"].m, d[d.family == "exists"].yes)), gamma=gamma(dl),
                     **{f"delta_N{n}": float(dl.delta[dl.N == n].mean()) for n in NS}, **exists_position(d),
                     **{f"d_{bn}_N{n}": float(dl.delta[(dl.bin == bn) & (dl.N == n)].mean()) for bn in ("앞", "가운데", "뒤") for n in NS})
            if s == star or s == "0.00":
                r["gamma_lo"], r["gamma_hi"] = gamma_ci(dl, a.nb, rng, False)
                r["gamma_cls_lo"], r["gamma_cls_hi"] = gamma_ci(dl, a.nb, rng, True)
            rows.append(r)
        T = pd.DataFrame([r for r in rows if r["model"] == t]).set_index("sigma")
        say("test (σ별):")
        say(T[["auc_forall", "auc_N2", "auc_N8", "auc_exists", "gamma", "spread", "exacc_앞", "exacc_가운데", "exacc_뒤"]].round(3).to_string())
        v0, vs = T.loc["0.00"], T.loc[star]
        res[t] = dict(star=star, van=v0, sofa=vs, m1_up8=m1_up8, b_gain=fa_auc(b) - v0.auc_forall)
        say(f"σ*={star}: γ {vs.gamma:.2f} [쌍 {vs.gamma_lo:.2f}, {vs.gamma_hi:.2f}] [클래스 {vs.gamma_cls_lo:.2f}, {vs.gamma_cls_hi:.2f}]"
            f" | 바닐라 γ {v0.gamma:.2f} [{v0.gamma_lo:.2f}, {v0.gamma_hi:.2f}]")
        say(f"  ∀ AUC 전체 {v0.auc_forall:.3f} → {vs.auc_forall:.3f} ({vs.auc_forall - v0.auc_forall:+.3f}), b 학생 개선 {res[t]['b_gain']:+.3f}")
        say(f"  ∀ AUC N=8 {vs.auc_N8:.3f}, 바닐라 m1 상한 N=8 {m1_up8:.3f}, 격차 {m1_up8 - vs.auc_N8:.3f}")
        say(f"  ∃ 위치 편차 {v0.spread:.3f} → {vs.spread:.3f} (감소 {1 - vs.spread / v0.spread:+.1%})" if v0.spread > 0 else "  ∃ 위치 편차 0")
        say("  자리 구간별 Δ (σ*): " + ", ".join(f"{bn} N2 {vs[f'd_{bn}_N2']:.2f} N4 {vs[f'd_{bn}_N4']:.2f} N8 {vs[f'd_{bn}_N8']:.2f}" for bn in ("앞", "가운데", "뒤")))
    pd.DataFrame(rows).to_csv(f"{OUT}/summary.csv", index=False)

    say("\n######## 사전 예측 판정 (sofa_baseline.md 6절)")
    ok = lambda b: "맞음" if b else "틀림"  # noqa: E731
    red = {t: 1 - r["sofa"].spread / r["van"].spread if r["van"].spread > 0 else 0.0 for t, r in res.items()}
    say("P160 ∃ 위치 편차 25% 이상 감소 (1개 이상):", {t: f"{v:+.1%}" for t, v in red.items()}, "->", ok(any(v >= .25 for v in red.values())))
    say("P161 σ* γ CI 하한 > 0.5 (둘 다):", {t: round(r["sofa"].gamma_lo, 2) for t, r in res.items()}, "->",
        ok(all(r["sofa"].gamma_lo > .5 for r in res.values())))
    gap = {t: r["m1_up8"] - r["sofa"].auc_N8 for t, r in res.items()}
    say("P162 m1 상한 − σ* ∀ AUC(N=8) ≥ .10 (둘 다):", {t: round(v, 3) for t, v in gap.items()}, "->", ok(all(v >= .10 for v in gap.values())))
    gain = {t: r["sofa"].auc_forall - r["van"].auc_forall for t, r in res.items()}
    say("P163 개선 < +.05 이고 b 개선보다 작음 (둘 다):", {t: (round(gain[t], 3), round(res[t]["b_gain"], 3)) for t in res}, "->",
        ok(all(gain[t] < .05 and gain[t] < res[t]["b_gain"] for t in res)))
    p164 = {}
    for t, r in res.items():
        s = r["sofa"]
        p164[t] = {"앞": s["d_앞_N8"] < s["d_앞_N2"] / 2, "가운데": s["d_가운데_N8"] < s["d_가운데_N4"] / 2, "뒤": s["d_뒤_N8"] < s["d_뒤_N2"] / 2}
    say("P164 자리 구간마다 Δ(8) < Δ(기준)/2 (가운데 기준은 N=4):", p164, "->", ok(all(all(v.values()) for v in p164.values())))
    hyp = {}
    for t, r in res.items():
        s, g = r["sofa"], gain[t]
        if red[t] < .10 and abs(g) < .02:
            hyp[t] = "H-nothing"
        elif s.gamma_lo > .5 and g < .05:
            hyp[t] = "H-aggregation" if red[t] > 0 else "H-aggregation (위치 편차는 줄지 않음)"
        elif s.gamma_hi < .5 and g >= .10:
            hyp[t] = "H-position"
        else:
            hyp[t] = "판정 경계"
    say("가설 판정 (5절):", hyp)
    Path(f"{OUT}/sofa.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
