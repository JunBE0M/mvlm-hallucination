"""토큰 수 통제 회귀 (log Δ ~ log N + log 총 시각 토큰) 의 신뢰구간 확인 (docs/token_control.md 10절). 사후 확인이다.
CPU, 레포 루트에서:

    python scripts/token_reg_check.py [--seeds 1 2 3] [--models qwen3b qwen7b qwen3vl8b] [--nb 2000]

확인하는 것
  1. 설계: 회귀에 쓴 8칸의 (N, 총 시각 토큰), log N 과 log T 의 상관과 VIF.
  2. 보고한 CI 의 재현: 쌍 재추출 (N 마다 쌍을 뽑고 같은 N 의 모든 칸에 같은 쌍). scripts/token_control_analysis.py 와 같은 방식.
  3. 재추출 단위를 바꾼 CI: 클래스 단위 (같은 클래스의 쌍을 묶어서 뽑음). seed 별 점추정.
  4. 칸 평균 8개에 대한 OLS 의 고전적 CI (잔차 자유도 5). 쌍 재추출 CI 는 "모형이 칸 평균에 맞지 않는 정도"를 담지 않는다.
  5. 민감도: 칸을 하나씩 뺀 추정의 범위, seed × 칸 평균 24개 (seed 고정효과), 보조 실험 칸을 넣은 12칸, Δ 대신 실효 가중치 w.
출력: results/tokctl/analysis/reg_check.txt, reg_check.csv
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
from make_token_cells import CELLS  # noqa: E402
from token_control_analysis import NAMES, NS, deltas, load_cell, load_m1, single_stats  # noqa: E402

T5, T19 = 2.5706, 2.0930          # t 분포 0.975 분위 (자유도 5, 19)
MAIN = [(n, "k1") for n in NS] + [(n, k) for a, n, k in CELLS if a == "main"]
AUX = [(n, k) for a, n, k in CELLS if a == "aux"]


def ols(X, y):
    """계수, 고전적 표준오차, R²."""
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ b
    df = len(y) - X.shape[1]
    s2 = float(r @ r) / df
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    return b, se, 1 - float(r @ r) / float(((y - y.mean()) ** 2).sum()), df


def fit(mu: dict, tok: dict, cells) -> tuple[float, float]:
    y = np.array([mu[c] for c in cells])
    if not (y > 0).all():
        return float("nan"), float("nan")
    X = np.column_stack([np.ones(len(cells)), np.log([c[0] for c in cells]), np.log([tok[c] for c in cells])])
    b = np.linalg.lstsq(X, np.log(y), rcond=None)[0]
    return float(b[1]), float(b[2])


def pc(v):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def f2(x, lo, hi) -> str:
    return f"{x:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def analyze(tag, a, rng, say) -> list[dict]:
    need = sorted(set(MAIN) | set(AUX))
    cells = {}
    for n, k in need:
        parts = [load_cell(tag, S, n, k, a.raw, a.base_raw) for S in a.seeds]
        if any(p is None for p in parts):
            say(f"[{tag}] 결과가 없는 칸 ({n}, {k}) -> 건너뜀")
            return []
        cells[(n, k)] = pd.concat(parts, ignore_index=True)
    D = {c: deltas(d) for c, d in cells.items()}
    tok = {c: float(cells[c].vis.mean()) for c in cells}
    one = {c: load_m1(tag, c[0], c[1], a.raw, a.base_raw, cells[c]) for c in cells}
    dd = {c: (single_stats(s)["d"] if s is not None and len(s) else float("nan")) for c, s in one.items()}
    idx = {n: D[(n, "k1")].index for n in NS}
    arr = {c: D[c].reindex(idx[c[0]]).to_numpy() for c in cells}
    cls = {}
    for n in NS:
        base = cells[(n, "k1")]
        m = base[base.family == "forall"].drop_duplicates(["seed", "pair_id"]).set_index(["seed", "pair_id"]).cls
        cls[n] = m.reindex(idx[n]).to_numpy()
    seed_of = {n: idx[n].get_level_values("seed").to_numpy() for n in NS}
    name = NAMES.get(tag, tag)
    out = []
    say(f"\n######## {name}  (seed {list(a.seeds)})")

    # 1. 설계
    lN, lT = np.log([c[0] for c in MAIN]), np.log([tok[c] for c in MAIN])
    r = float(np.corrcoef(lN, lT)[0, 1])
    say("1. 회귀에 쓴 8칸 (N, k): 총 시각 토큰 / 쌍 수 / 평균 Δ")
    say("   " + " | ".join(f"({c[0]}, {c[1]}): {tok[c]:.0f} / {int((~np.isnan(arr[c])).sum())} / {np.nanmean(arr[c]):.3f}" for c in MAIN))
    say(f"   log N 과 log T 의 상관 {r:+.3f}, VIF {1 / (1 - r * r):.2f}. 쌍 수는 N 마다 {', '.join(f'N={n}: {len(idx[n])}' for n in NS)} (seed {len(a.seeds)}개 합)")

    def stats(sample, which=MAIN, use_w=False):
        mu = {c: np.nanmean(arr[c][sample[c[0]]]) for c in which}
        if use_w:
            mu = {c: mu[c] / dd[c] for c in which}
        return fit(mu, tok, which)

    full = {n: np.arange(len(idx[n])) for n in NS}
    bN, bT = stats(full)

    # 2. 보고한 방식 재현
    bs = np.array([stats({n: rng.integers(0, len(idx[n]), len(idx[n])) for n in NS}) for _ in range(a.nb)])
    ciN, ciT = pc(bs[:, 0]), pc(bs[:, 1])
    say(f"2. 쌍 재추출 {a.nb}회 (보고한 방식): b_N {f2(bN, *ciN)}, b_T {f2(bT, *ciT)}")
    say(f"   b_T 의 재추출 분포: 0 보다 큰 비율 {np.mean(bs[:, 1] > 0):.3f}, |b_T| < 0.1 인 비율 {np.mean(np.abs(bs[:, 1]) < 0.1):.3f}, |b_T| < 0.3 인 비율 {np.mean(np.abs(bs[:, 1]) < 0.3):.3f}")
    out.append(dict(모델=name, 방법="쌍 재추출 (보고한 방식)", b_N=bN, b_N_lo=ciN[0], b_N_hi=ciN[1], b_T=bT, b_T_lo=ciT[0], b_T_hi=ciT[1]))

    # 3. 클래스 단위 재추출, seed 별
    classes = sorted({c for n in NS for c in cls[n] if isinstance(c, str)})
    where = {n: {c: np.flatnonzero(cls[n] == c) for c in classes} for n in NS}
    bc = []
    for _ in range(a.nb):
        pick = rng.integers(0, len(classes), len(classes))
        s = {n: np.concatenate([where[n][classes[i]] for i in pick]) for n in NS}
        bc.append(stats(s) if all(len(v) for v in s.values()) else (np.nan, np.nan))
    bc = np.array(bc)
    cN, cT = pc(bc[:, 0]), pc(bc[:, 1])
    say(f"3. 클래스 단위 재추출 {a.nb}회 (클래스 {len(classes)}개): b_N {f2(bN, *cN)}, b_T {f2(bT, *cT)}")
    out.append(dict(모델=name, 방법=f"클래스 단위 재추출 ({len(classes)}개)", b_N=bN, b_N_lo=cN[0], b_N_hi=cN[1], b_T=bT, b_T_lo=cT[0], b_T_hi=cT[1]))
    per = []
    for S in a.seeds:
        s = {n: np.flatnonzero(seed_of[n] == S) for n in NS}
        per.append(stats(s))
        out.append(dict(모델=name, 방법=f"seed {S} 만 (점추정)", b_N=per[-1][0], b_T=per[-1][1]))
    say("   seed 별 점추정: " + " | ".join(f"seed {S}: b_N {x:+.3f}, b_T {y:+.3f}" for S, (x, y) in zip(a.seeds, per)))

    # 4. 칸 평균 8개에 대한 OLS
    y = np.log([np.nanmean(arr[c]) for c in MAIN])
    X = np.column_stack([np.ones(len(MAIN)), lN, lT])
    b, se, r2, df = ols(X, y)
    say(f"4. 칸 평균 8개 OLS (잔차 자유도 {df}, R² {r2:.4f}): b_N {f2(b[1], b[1] - T5 * se[1], b[1] + T5 * se[1])}, b_T {f2(b[2], b[2] - T5 * se[2], b[2] + T5 * se[2])}")
    out.append(dict(모델=name, 방법="칸 평균 8개 OLS (자유도 5)", b_N=b[1], b_N_lo=b[1] - T5 * se[1], b_N_hi=b[1] + T5 * se[1],
                    b_T=b[2], b_T_lo=b[2] - T5 * se[2], b_T_hi=b[2] + T5 * se[2]))
    #    토큰 항을 뺀 모형과 N 항을 뺀 모형의 R²
    _, _, r2N, _ = ols(X[:, :2], y)
    _, _, r2T, _ = ols(X[:, [0, 2]], y)
    say(f"   log N 만 넣은 모형의 R² {r2N:.4f} | log T 만 넣은 모형의 R² {r2T:.4f}")

    # 5. 민감도
    loo = np.array([stats(full, [c for c in MAIN if c != drop]) for drop in MAIN])
    say(f"5. 칸을 하나씩 뺀 추정의 범위: b_N {loo[:, 0].min():+.3f} ~ {loo[:, 0].max():+.3f}, b_T {loo[:, 1].min():+.3f} ~ {loo[:, 1].max():+.3f}")
    rows, ys = [], []
    for si, S in enumerate(a.seeds):
        for c in MAIN:
            v = np.nanmean(arr[c][seed_of[c[0]] == S])
            if v > 0:
                e = np.zeros(len(a.seeds))
                e[si] = 1
                rows.append([*e, np.log(c[0]), np.log(tok[c])])
                ys.append(np.log(v))
    if len(ys) == len(a.seeds) * len(MAIN):
        b2, se2, r22, df2 = ols(np.array(rows), np.array(ys))
        t = T19 if df2 == 19 else 2.0
        i = len(a.seeds)
        say(f"   seed × 칸 평균 {len(ys)}개, seed 고정효과 (잔차 자유도 {df2}, R² {r22:.4f}): b_N {f2(b2[i], b2[i] - t * se2[i], b2[i] + t * se2[i])}, "
            f"b_T {f2(b2[i + 1], b2[i + 1] - t * se2[i + 1], b2[i + 1] + t * se2[i + 1])}")
        out.append(dict(모델=name, 방법=f"seed × 칸 평균 {len(ys)}개 OLS (seed 고정효과)", b_N=b2[i], b_N_lo=b2[i] - t * se2[i], b_N_hi=b2[i] + t * se2[i],
                        b_T=b2[i + 1], b_T_lo=b2[i + 1] - t * se2[i + 1], b_T_hi=b2[i + 1] + t * se2[i + 1]))
    for label, which, use_w in (("주 실험 8칸, 실효 가중치 w", MAIN, True), ("보조 실험 칸 포함 12칸, Δ", MAIN + AUX, False),
                                ("보조 실험 칸 포함 12칸, 실효 가중치 w", MAIN + AUX, True)):
        if use_w and any(np.isnan(dd[c]) for c in which):
            say(f"   {label}: 단일 사진 margin 이 없는 칸이 있어 건너뜀")
            continue
        p = stats(full, which, use_w)
        bb = np.array([stats({n: rng.integers(0, len(idx[n]), len(idx[n])) for n in NS}, which, use_w) for _ in range(a.nb)])
        say(f"   {label} (쌍 재추출): b_N {f2(p[0], *pc(bb[:, 0]))}, b_T {f2(p[1], *pc(bb[:, 1]))}")
        out.append(dict(모델=name, 방법=label, b_N=p[0], b_N_lo=pc(bb[:, 0])[0], b_N_hi=pc(bb[:, 0])[1], b_T=p[1], b_T_lo=pc(bb[:, 1])[0], b_T_hi=pc(bb[:, 1])[1]))
    return out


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
    lines = []

    def say(*x):
        s = " ".join(str(v) for v in x)
        print(s)
        lines.append(s)

    say("토큰 수 통제 회귀의 신뢰구간 확인: log(평균 Δ) = a + b_N · log N + b_T · log(총 시각 토큰). 사후 확인 (사전 예측 P91 의 기준은 b_N 의 CI 상한 < −0.5, |b_T| 점추정 < 0.3).")
    rows = []
    for t in a.models:
        rows += analyze(t, a, rng, say)
    pd.DataFrame(rows).to_csv(f"{a.out}/reg_check.csv", index=False)
    Path(f"{a.out}/reg_check.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
