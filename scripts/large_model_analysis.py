"""큰 모델(Qwen2.5-VL-32B) 분석과 사전 예측 P150–P156 판정 (docs/large_model.md 4–5절). CPU, 레포 루트에서:

    python scripts/large_model_analysis.py [--nb 2000]

입력:
  results/coco2017_custom/raw/vanilla/coco2017_s{S}_e1_test_{tag}.csv           (S = 1, 2, 3)
  results/coco2017_custom/raw/m1/coco2017_s{S}_m1_{single,agg}_test_{tag}.csv
  results/polarity/raw/pol_s1_main_e1_qwen32b.csv                               (극성, seed 1)
출력: results/large_model/analysis/{large_model.txt, summary.csv, polarity_qwen32b.csv}

- 기본 지표는 scripts/nonqwen_analysis.py 의 analyze 를 그대로 쓴다 (∀·∃ AUC, γ, m1 상한, 단일 사진 AUC, β).
- 격차 = m1 상한(사진별 판단의 min) ∀ AUC − 바닐라 ∀ AUC, 둘 다 N=8, seed 평균 (4절 표의 정의).
- P151: 같은 (seed, pair_id, N) 쌍을 32B 와 7B 에서 같이 재추출한 γ 차이. 클래스 단위 재추출도 함께 낸다.
- 극성은 scripts/polarity_analysis.py 의 load_subject / analyze / pattern 을 그대로 쓴다 (seed 1, 주 문형).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import nonqwen_analysis as nq  # noqa: E402
import polarity_analysis as pa  # noqa: E402
from src.bench_mih import auc  # noqa: E402

R = "results/coco2017_custom/raw"
OUT = "results/large_model/analysis"
TAGS = {"qwen3b": "Qwen2.5-VL-3B", "qwen7b": "Qwen2.5-VL-7B", "qwen32b": "Qwen2.5-VL-32B"}
SEEDS = (1, 2, 3)
NS = pa.NS


def verify_committed(doc="docs/large_model.md") -> str:
    """예측 문서가 커밋되어 있고 작업 트리에서 5절이 바뀌지 않았는지."""
    log = subprocess.run(["git", "log", "-1", "--format=%h %ci", "--", doc], capture_output=True, text=True).stdout.strip()
    if not log:
        raise SystemExit(f"{doc} 가 커밋되지 않았다. 예측을 먼저 커밋한다.")
    diff = subprocess.run(["git", "diff", "HEAD", "--", doc], capture_output=True, text=True).stdout
    if "사전 예측" in diff or "P15" in diff:
        raise SystemExit(f"{doc} 의 예측 절이 커밋 뒤 바뀌었다.")
    return log


def deltas(tag: str) -> pd.DataFrame:
    """최소 쌍 Δ: index (seed, pair_id, N), 열 delta, cls."""
    rows = []
    for S in SEEDS:
        d = nq.load(tag, S)
        fa = d[d.family == "forall"]
        P = fa.pivot_table(index=["seed", "pair_id", "N"], columns="yes", values="m").dropna()
        dl = (P[True] - P[False]).rename("delta").to_frame()
        cls = fa.drop_duplicates("pair_id").set_index("pair_id").cls
        dl["cls"] = cls.loc[dl.index.get_level_values("pair_id")].to_numpy()
        rows.append(dl)
    return pd.concat(rows)


def gamma_vec(D: pd.DataFrame) -> float:
    return nq.gamma_of({n: D.delta[D.index.get_level_values("N") == n].to_numpy() for n in NS})


def paired_gamma_diff(A: pd.DataFrame, B: pd.DataFrame, nb: int, rng, by_class: bool) -> tuple[float, float, float]:
    """γ(A) − γ(B), 같은 쌍을 같이 재추출. by_class 면 클래스를 재추출 단위로."""
    J = A[["delta", "cls"]].join(B[["delta"]], rsuffix="_b", how="inner")
    Nv = J.index.get_level_values("N").to_numpy()
    ga = lambda ix: nq.gamma_of({n: J.delta.to_numpy()[ix][Nv[ix] == n] for n in NS})  # noqa: E731
    gb = lambda ix: nq.gamma_of({n: J.delta_b.to_numpy()[ix][Nv[ix] == n] for n in NS})  # noqa: E731
    allix = np.arange(len(J))
    est = ga(allix) - gb(allix)
    bs = []
    if by_class:
        groups = [np.flatnonzero(J.cls.to_numpy() == c) for c in J.cls.unique()]
        for _ in range(nb):
            ix = np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))])
            bs.append(ga(ix) - gb(ix))
    else:
        byN = {n: np.flatnonzero(Nv == n) for n in NS}
        for _ in range(nb):
            ix = np.concatenate([rng.choice(v, len(v)) for v in byN.values()])
            bs.append(ga(ix) - gb(ix))
    bs = np.array(bs)
    bs = bs[~np.isnan(bs)]
    return float(est), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def class_gamma_ci(D: pd.DataFrame, nb: int, rng) -> tuple[float, float]:
    groups = [np.flatnonzero(D.cls.to_numpy() == c) for c in D.cls.unique()]
    bs = []
    for _ in range(nb):
        ix = np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))])
        bs.append(gamma_vec(D.iloc[ix]))
    bs = np.array(bs)
    bs = bs[~np.isnan(bs)]
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def n8_gap(tag: str) -> dict:
    """N=8 에서 바닐라 ∀ AUC, m1 상한 ∀ AUC (seed 평균)."""
    v, u = [], []
    for S in SEEDS:
        d = nq.load(tag, S)
        f8 = d[(d.family == "forall") & (d.N == 8)]
        v.append(auc(f8.m, f8.yes))
        A = pd.read_csv(f"{R}/m1/coco2017_s{S}_m1_agg_test_{tag}.csv").drop_duplicates("qid")
        a8 = A[A.qtype.str.startswith("forall") & (A.N == 8)]
        u.append(auc(a8.m_min, a8.answer == "Yes"))
    return dict(auc8_vanilla=float(np.mean(v)), auc8_m1=float(np.mean(u)), gap8=float(np.mean(u) - np.mean(v)))


def hypothesis(r: dict) -> str:
    if r["single_auc"] < .97:
        return "H-weak (단일 사진 AUC < .97, 해석 제외)"
    if .05 <= r["gap8"] < .10:
        return "판정 경계 (격차 .05–.10)"
    if r["gamma_lo"] <= 0 and r["gap8"] < .05:
        return "H-scale"
    if r["gap8"] >= .10 and r["auc_exists"] >= .95:
        if r["gamma_lo"] > 0.5:
            return "H-persist"
        if r["gamma_lo"] > 0:
            return "H-weaken"
    return "기타"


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
    res = {}
    for t in TAGS:
        r = nq.analyze(t, list(SEEDS), a.nb, rng)
        r.update(n8_gap(t))
        Dt = deltas(t)
        r["gamma_cls_lo"], r["gamma_cls_hi"] = class_gamma_ci(Dt, a.nb, rng)
        res[t] = r
    T = pd.DataFrame(res).T
    T.insert(0, "모델", [TAGS[t] for t in T.index])
    T.to_csv(f"{OUT}/summary.csv")
    cols = ["auc_N2", "auc_N8", "auc_forall", "auc_exists", "auc8_vanilla", "auc8_m1", "gap8", "m1_upper", "single_auc",
            "gamma", "gamma_lo", "gamma_hi", "gamma_cls_lo", "gamma_cls_hi", "beta_forall", "beta_exists", "acc0", "yes_ratio"]
    say("\n######## 3B · 7B · 32B (test, seed 1–3)")
    say(T.set_index("모델")[cols].astype(float).round(3).T.to_string())

    r32, r7 = res["qwen32b"], res["qwen7b"]
    D32, D7 = deltas("qwen32b"), deltas("qwen7b")
    d_pair = paired_gamma_diff(D32, D7, a.nb, rng, by_class=False)
    d_cls = paired_gamma_diff(D32, D7, a.nb, rng, by_class=True)
    say(f"\nγ(32B) − γ(7B): {d_pair[0]:+.3f}, 쌍 재추출 [{d_pair[1]:+.3f}, {d_pair[2]:+.3f}], 클래스 재추출 [{d_cls[1]:+.3f}, {d_cls[2]:+.3f}]")

    # 극성 (seed 1, 주 문형)
    D = pa.load_subject(1, "qwen32b", None, "results/polarity/raw", R, False)
    ev = pd.read_csv(f"{R}/m1/coco2017_s1_m1_single_test_qwen32b.csv").drop_duplicates("key").set_index("key").m
    P, extra = pa.analyze(D, ev, a.nb, rng)
    P.to_csv(f"{OUT}/polarity_qwen32b.csv")
    say("\n######## 극성 2×2 (32B, seed 1, 주 문형)")
    say(P[["칸", "n", "auc", "auc_N2", "auc_N8", "gamma", "gamma_lo", "gamma_hi", "판정", "극단대조_auc", "beta_norm", "yes_ratio"]].round(3).to_string())
    pat = pa.pattern(P)
    say("패턴:", pat, "| corr(All, −NotAll):", round(extra.get("corr_all_notall", float("nan")), 3))

    say("\n######## 사전 예측 판정 (large_model.md 5절)")
    ok = lambda b: "맞음" if b else "틀림"  # noqa: E731
    p150 = (r32["auc_N2"] - r32["auc_N8"] >= .08) and r32["auc_exists"] >= .95
    say(f"P150 현상: AUC N=2 − N=8 = {r32['auc_N2'] - r32['auc_N8']:.3f} (≥ .08), ∃ AUC {r32['auc_exists']:.3f} (≥ .95) -> {ok(p150)}")
    p151 = r32["gamma"] < r7["gamma"] and d_pair[2] < 0
    say(f"P151 크기 추세: γ 32B {r32['gamma']:.2f} 대 7B {r7['gamma']:.2f}, 차이 CI 상한 {d_pair[2]:+.3f} (< 0) -> {ok(p151)}")
    p152 = r32["gamma_lo"] > 0 and r32["gap8"] >= .10
    say(f"P152 사라지지 않음: γ {r32['gamma']:.2f} [{r32['gamma_lo']:.2f}, {r32['gamma_hi']:.2f}] (하한 > 0), 격차 {r32['gap8']:.3f} (≥ .10) -> {ok(p152)}")
    p153 = r32["gamma_lo"] > 0.5
    say(f"P153 희석 강도: γ CI 하한 {r32['gamma_lo']:.2f} (> 0.5) -> {ok(p153)}")
    p154 = r32["single_auc"] >= .97 and r32["m1_upper"] >= .97
    say(f"P154 인식 실패 아님: 단일 사진 AUC {r32['single_auc']:.3f}, m1 상한 ∀ AUC {r32['m1_upper']:.3f} (둘 다 ≥ .97) -> {ok(p154)}")
    p155 = r32["beta_forall"] < 1 and r32["beta_exists"] < -1
    say(f"P155 집계 비대칭: β∀ {r32['beta_forall']:+.2f} (< +1), β∃ {r32['beta_exists']:+.2f} (< −1) -> {ok(p155)}")
    v = P["판정"]
    p156 = v["all"] != "희석 없음" and v["notall_a"] != "희석 없음" and v["any"] == "희석 없음" and v["none_a"] == "희석 없음"
    say(f"P156 극성: All {v['all']}, NotAll {v['notall_a']}, Any {v['any']}, None {v['none_a']} -> {ok(p156)}")
    say(f"\n가설 판정 (4절): {hypothesis(r32)}")
    Path(f"{OUT}/large_model.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
