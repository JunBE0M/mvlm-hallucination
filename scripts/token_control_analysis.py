"""토큰 수 통제 분석과 사전 예측 판정 (docs/token_control.md, P89–P93 주 실험, P103–P105 보조 실험). CPU, 레포 루트에서:

    python scripts/token_control_analysis.py [--seeds 1 2 3] [--models qwen3b qwen7b qwen3vl8b] [--nb 2000]

입력
  - 새 칸: results/tokctl/raw/tok_s{S}_N{n}_{k}_e1_{tag}.csv (다중 사진), tok_s1_N{n}_{k}_m1_{tag}.csv (단일 사진, seed 1)
  - 표준 칸(k1): <base_raw>/vanilla/coco2017_s{S}_e1_test_{tag}.csv, <base_raw>/m1/coco2017_s{S}_m1_single_test_{tag}.csv
규약 (실행 전 고정)
  - 판정은 주 실험(해상도를 높이는 방향)으로만 한다. 보조 실험(낮추는 방향)은 docs/token_control.md 7-2 의 표로 읽는다.
  - Δ = 최소 쌍의 m(정답 Yes) − m(정답 No). γ = −(log 평균Δ 대 log N 기울기).
  - 실효 가중치 w = Δ ÷ d. d = 그 칸의 해상도에서 잰 단일 사진 margin (있음 사진 평균 m − 없음 사진 평균 m, seed 1).
    같은 N 안에서는 Δ ÷ (d/N) 과 비율이 같다. 해상도가 증거를 바꾸는 효과를 뺀 값이며, 보조 실험은 w 로 해석한다.
  - 주 실험 판정: |γ_B − γ_std| ≤ 0.3 이고 Δ(N=2,k4) ÷ Δ(N=2,k1) ≥ 0.7 -> H-N / γ_B 의 CI 가 0 을 포함하고 그 비율 < 0.5 -> H-L / 그 밖 H-Mix.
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
from make_token_cells import CELLS, DIAG, out_name  # noqa: E402
from src.bench_mih import auc  # noqa: E402

NAMES = {"qwen3b": "Qwen2.5-VL-3B", "qwen7b": "Qwen2.5-VL-7B", "qwen3vl8b": "Qwen3-VL-8B"}
NS = (2, 4, 6, 8)


def load_cell(tag, S, n, k, raw, base_raw):
    p = f"{base_raw}/vanilla/coco2017_s{S}_e1_test_{tag}.csv" if k == "k1" else out_name("e1", S, n, k, tag).replace("results/tokctl/raw", raw)
    if not os.path.exists(p):
        return None
    d = pd.read_csv(p).drop_duplicates("qid")
    d = d[d.N == n].copy()
    d["seed"] = S
    d["vis"] = d.n_image_tokens.map(lambda s: sum(ast.literal_eval(s)) if isinstance(s, str) else float("nan"))
    d["yes"] = d.answer == "Yes"
    d["family"] = d.qtype.str.split("_").str[0]
    return d


def load_m1(tag, n, k, raw, base_raw, cell_q: pd.DataFrame):
    """그 칸(seed 1)의 ∀ 문항에 나오는 (클래스, 사진)의 단일 사진 점수."""
    p = f"{base_raw}/m1/coco2017_s1_m1_single_test_{tag}.csv" if k == "k1" else out_name("m1", 1, n, k, tag).replace("results/tokctl/raw", raw)
    if not os.path.exists(p):
        return None
    s = pd.read_csv(p).drop_duplicates("key").set_index("key")
    q = cell_q[(cell_q.seed == 1) & (cell_q.family == "forall")]
    keys = sorted({f"{c.replace(' ', '_')}|{i}" for c, ids in zip(q.cls, q.image_ids.map(ast.literal_eval)) for i in ids})
    return s.loc[[k_ for k_ in keys if k_ in s.index]]


def single_stats(s: pd.DataFrame) -> dict:
    pres = s.present.astype(bool).to_numpy()
    m = s.m.to_numpy(float)
    return dict(n=len(s), auc1=auc(m, pres), hit=float((m[pres] > 0).mean()), fy=float((m[~pres] > 0).mean()),
                m_present=float(m[pres].mean()), m_absent=float(m[~pres].mean()), d=float(m[pres].mean() - m[~pres].mean()))


def deltas(d: pd.DataFrame) -> pd.Series:
    """(seed, pair_id) -> Δ. ∀ 최소 쌍."""
    f = d[d.family == "forall"]
    P = f.pivot_table(index=["seed", "pair_id"], columns="yes", values="m").dropna()
    return (P[True] - P[False]).rename("delta")


def slope(xs, ys) -> float:
    ys = np.asarray(ys, float)
    return float("nan") if (ys <= 0).any() else float(-np.polyfit(np.log(xs), np.log(ys), 1)[0])


def analyze(tag, seeds, raw, base_raw, nb, rng, say):
    cells = {}
    need = sorted({(n, "k1") for n in NS} | {(n, k) for _, n, k in CELLS})
    for n, k in need:
        parts = [load_cell(tag, S, n, k, raw, base_raw) for S in seeds]
        if any(p is None for p in parts):
            continue
        cells[(n, k)] = pd.concat(parts, ignore_index=True)
    missing = [c for c in need if c not in cells]
    if missing:
        say(f"[{tag}] 결과가 없는 칸: {missing} -> 건너뜀")
        return None
    D = {c: deltas(d) for c, d in cells.items()}
    one = {c: load_m1(tag, c[0], c[1], raw, base_raw, cells[c]) for c in cells}
    st = {c: (single_stats(s) if s is not None and len(s) else None) for c, s in one.items()}
    rows = []
    for (n, k), d in cells.items():
        fa, ex = d[d.family == "forall"], d[d.family == "exists"]
        arm = next((a for a, n_, k_ in CELLS if (n_, k_) == (n, k)), "표준")
        s = st[(n, k)] or {}
        w = D[(n, k)].mean() / s["d"] if s else float("nan")
        rows.append(dict(arm=arm, N=n, k=k, 사진당_토큰=d.vis.mean() / n, 총_시각_토큰=d.vis.mean(), 시퀀스_길이=d.n_input_tokens.mean(),
                         auc_forall=fa.groupby("seed").apply(lambda g: auc(g.m, g.yes), include_groups=False).mean(),
                         auc_exists=ex.groupby("seed").apply(lambda g: auc(g.m, g.yes), include_groups=False).mean() if len(ex) else float("nan"),
                         delta=D[(n, k)].mean(), n_pairs=len(D[(n, k)]), w=w,
                         **{f"single_{a}": s.get(a, float("nan")) for a in ("n", "auc1", "hit", "fy", "m_present", "m_absent", "d")}))
    T = pd.DataFrame(rows).sort_values(["arm", "N", "k"]).reset_index(drop=True)
    tok = {c: cells[c].vis.mean() for c in cells}
    dd = {c: (st[c]["d"] if st[c] else float("nan")) for c in cells}

    # 재추출: N 마다 쌍을 뽑고, 같은 N 의 모든 칸에 같은 쌍을 쓴다
    idx = {n: D[(n, "k1")].index for n in NS}
    arr = {c: D[c].reindex(idx[c[0]]).to_numpy() for c in cells}

    def stats(sample):   # sample: {N: 위치 배열} -> 지표 dict
        mu = {c: np.nanmean(arr[c][sample[c[0]]]) for c in cells}
        w = {c: mu[c] / dd[c] for c in cells}
        o = dict(g_std=slope(NS, [mu[(n, "k1")] for n in NS]),
                 g_B=slope(NS, [mu[c] for c in DIAG["main"]]), g_aux=slope(NS, [mu[c] for c in DIAG["aux"]]),
                 gw_std=slope(NS, [w[(n, "k1")] for n in NS]), gw_B=slope(NS, [w[c] for c in DIAG["main"]]),
                 gw_aux=slope(NS, [w[c] for c in DIAG["aux"]]),
                 A_2k4=mu[(2, "k4")] / mu[(2, "k1")], A_2k2=mu[(2, "k2")] / mu[(2, "k1")], A_4k2=mu[(4, "k2")] / mu[(4, "k1")],
                 Aw_2k4=w[(2, "k4")] / w[(2, "k1")], Aw_8k025=w[(8, "k025")] / w[(8, "k1")], Aw_8k050=w[(8, "k050")] / w[(8, "k1")],
                 A_8k025=mu[(8, "k025")] / mu[(8, "k1")])
        reg = [c for c in cells if c[1] == "k1" or c in [(n, k) for a, n, k in CELLS if a == "main"]]
        y = np.array([mu[c] for c in reg])
        if (y > 0).all():
            X = np.column_stack([np.ones(len(reg)), np.log([c[0] for c in reg]), np.log([tok[c] for c in reg])])
            o["b_N"], o["b_T"] = np.linalg.lstsq(X, np.log(y), rcond=None)[0][1:]
        else:
            o["b_N"] = o["b_T"] = float("nan")
        return o

    pt = stats({n: np.arange(len(idx[n])) for n in NS})
    bs = pd.DataFrame([stats({n: rng.integers(0, len(idx[n]), len(idx[n])) for n in NS}) for _ in range(nb)])
    ci = {k: (float(np.nanpercentile(bs[k], 2.5)), float(np.nanpercentile(bs[k], 97.5))) for k in pt}
    name = NAMES.get(tag, tag)
    say(f"\n######## {name}  (seed {list(seeds)})")
    pd.set_option("display.width", 260)
    say(T.round(3).to_string(index=False))
    f = lambda k: f"{pt[k]:+.2f} [{ci[k][0]:+.2f}, {ci[k][1]:+.2f}]"  # noqa: E731
    say(f"γ 표준 {f('g_std')} | 주 대각선 γ_B {f('g_B')} | 보조 대각선 {f('g_aux')}")
    say(f"실효 가중치 w 의 γ: 표준 {f('gw_std')} | 주 {f('gw_B')} | 보조 {f('gw_aux')}")
    say(f"통제 A (Δ 비율): N=2 k4/k1 {f('A_2k4')}, N=2 k2/k1 {f('A_2k2')}, N=4 k2/k1 {f('A_4k2')} | N=8 k025/k1 {f('A_8k025')}")
    say(f"통제 A (w 비율): N=2 k4/k1 {f('Aw_2k4')} | N=8 k025/k1 {f('Aw_8k025')}, N=8 k050/k1 {f('Aw_8k050')}")
    say(f"회귀 log Δ ~ log N + log(총 시각 토큰), 주 실험 칸 8개: b_N {f('b_N')}, b_T {f('b_T')}")
    main_v = ("H-N" if abs(pt["g_B"] - pt["g_std"]) <= 0.3 and pt["A_2k4"] >= 0.7 else
              "H-L" if ci["g_B"][0] <= 0 <= ci["g_B"][1] and pt["A_2k4"] < 0.5 else "H-Mix")
    aux_same = abs(pt["gw_aux"] - pt["gw_std"]) <= 0.4
    say(f"주 실험 판정: {main_v} | 보조 실험 (w 기준, γ 가 표준과 0.4 이내): {'같은 방향' if aux_same else '다름'}")
    return dict(tag=tag, T=T, pt=pt, ci=ci, st=st, main=main_v, aux_same=aux_same)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--models", nargs="+", default=["qwen3b", "qwen7b", "qwen3vl8b"])
    ap.add_argument("--raw", default="results/tokctl/raw")
    ap.add_argument("--base_raw", default="results/coco2017_custom/raw")
    ap.add_argument("--out", default=os.environ.get("OUT", "results/tokctl/analysis"))
    ap.add_argument("--nb", type=int, default=2000)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(0)
    L: list[str] = []

    def say(*x):
        s = " ".join(str(v) for v in x)
        print(s)
        L.append(s)

    R = [r for r in (analyze(t, a.seeds, a.raw, a.base_raw, a.nb, rng, say) for t in a.models) if r is not None]
    for r in R:
        r["T"].assign(model=r["tag"]).to_csv(f"{a.out}/cells_{r['tag']}.csv", index=False)
    say(f"\n######## 사전 예측 판정 (모델 {len(R)}/{len(a.models)}개)")
    if len(R) < len(a.models):
        say("모델이 모자라 판정하지 않는다.")
    else:
        ok = lambda b: "맞음" if b else "틀림"  # noqa: E731
        by = {r["tag"]: r for r in R}
        n = len(R)
        small = [t for t in ("qwen3b", "qwen7b") if t in by] or list(by)[:2]
        k1 = sum(abs(r["pt"]["g_B"] - r["pt"]["g_std"]) <= 0.3 for r in R)
        k2 = sum(by[t]["ci"]["g_B"][0] > 0.3 for t in small)
        say(f"P89 |γ_B − γ_std| ≤ 0.3: {k1}/{n} (기준 2), γ_B 의 CI 하한 > 0.3 ({', '.join(small)}): {k2}/{len(small)} ->", ok(k1 >= 2 and k2 == len(small)))
        k = sum(r["pt"]["A_2k4"] >= 0.7 for r in R)
        say(f"P90 Δ(N=2, k4) ÷ Δ(N=2, k1) ≥ 0.7: {k}/{n} (기준 2) ->", ok(k >= 2), {r["tag"]: round(r["pt"]["A_2k4"], 2) for r in R})
        k = sum(by[t]["ci"]["b_N"][1] < -0.5 and abs(by[t]["pt"]["b_T"]) < 0.3 for t in small)
        say(f"P91 b_N 의 CI 상한 < −0.5 이고 |b_T| < 0.3 ({', '.join(small)}): {k}/{len(small)} ->", ok(k == len(small)))

        def single_ok(r, cells, d_auc=0.005, d_hit=0.05):
            good = True
            for c in cells:
                s, s0 = r["st"].get(c), r["st"].get((c[0], "k1"))
                if not s or not s0:
                    return None
                good &= (s["auc1"] >= s0["auc1"] - d_auc) and abs(s["hit"] - s0["hit"]) <= d_hit
            return good
        v = [single_ok(r, [(2, "k2"), (2, "k4"), (4, "k2")]) for r in R]
        say(f"P92 k = 2·4 에서 단일 사진 AUC 가 .005 넘게 낮지 않고 적중 변화 ±5%p 안: {sum(bool(x) for x in v)}/{n} (기준 {n}) ->",
            "판정 불가 (단일 사진 결과 없음)" if None in v else ok(all(v)))
        main_cells = [(nn, kk) for arm, nn, kk in CELLS if arm == "main"]
        v = [all(float(r["T"][(r["T"].N == nn) & (r["T"].k == kk)].auc_exists.iloc[0]) >= 0.96 for nn, kk in main_cells) for r in R]
        say(f"P93 주 실험의 새 칸 4개 모두 ∃ AUC ≥ .96: {sum(v)}/{n} (기준 {n}) ->", ok(all(v)))
        dr = {r["tag"]: (r["st"][(8, "k025")]["d"] / r["st"][(8, "k1")]["d"] if r["st"].get((8, "k025")) and r["st"].get((8, "k1")) else None) for r in R}
        a1 = {r["tag"]: (r["st"][(8, "k025")]["auc1"] if r["st"].get((8, "k025")) else None) for r in R}
        if None in dr.values():
            say("P103 판정 불가 (k025 단일 사진 결과 없음)")
        else:
            say(f"P103 k = 1/4 에서 단일 사진 margin d 가 표준의 0.9배 미만: {sum(x < 0.9 for x in dr.values())}/{n} (기준 2), "
                f"단일 사진 AUC ≥ .97: {sum(x >= .97 for x in a1.values())}/{n} (기준 {n}) ->",
                ok(sum(x < 0.9 for x in dr.values()) >= 2 and all(x >= .97 for x in a1.values())), {t: round(x, 2) for t, x in dr.items()})
        k = sum(abs(r["pt"]["gw_aux"] - r["pt"]["gw_std"]) <= 0.4 for r in R)
        say(f"P104 보조 대각선의 γ (w 기준) 가 표준과 0.4 이내: {k}/{n} (기준 2) ->", ok(k >= 2))
        k = sum(r["pt"]["Aw_8k025"] < 1.5 for r in R)
        say(f"P105 N=8 에서 w(k = 1/4) ÷ w(k = 1) < 1.5: {k}/{n} (기준 2) ->", ok(k >= 2), {r["tag"]: round(r["pt"]["Aw_8k025"], 2) for r in R})
        say("주 실험 판정:", {r["tag"]: r["main"] for r in R}, "| 보조 실험이 같은 방향인가:", {r["tag"]: r["aux_same"] for r in R})
        say("해석은 docs/token_control.md 3절(주 실험)과 7-2 절(두 방향이 엇갈릴 때)의 표를 그대로 따른다.")
    Path(a.out, "report.txt").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
