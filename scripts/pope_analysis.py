"""POPE 평가 분석과 사전 예측 P170–P174 판정 (docs/general_ability.md 4–5절). CPU, 레포 루트에서:

    python scripts/pope_analysis.py [--nb 2000]

입력: data/pope/pope.jsonl, results/pope/raw/pope_e1_{tag}_{vanilla | s{S}_{student}}.csv
출력: results/pope/analysis/{pope.txt, metrics.csv, diffs.csv}

- 주 결과: seed 1–3 학습 사진과 겹치는 사진(in_train_any)의 문항을 뺀 부분집합. 전체 9,000문항은 보조.
- 지표 (임계값 0, Yes 가 양성): F1, 정확도, Yes 비율, 그리고 m 점수의 AUC. 분할별과 세 분할 평균.
- 차이의 CI: 사진 단위 재추출 2,000회. 같은 백본의 모든 모델이 같은 재추출 가중치를 쓴다 (학생 − 바닐라를 같은 표본에서 계산).
- P173 의 "b" 는 b(M2-Min) 학생 7개 모두로 본다 (7B seed 1, 3B·InternVL3 seed 1–3). 결과를 보기 전에 코드로 정했다.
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
from src.data import read_jsonl  # noqa: E402

RAW, OUT = "results/pope/raw", "results/pope/analysis"
SPLITS = ("random", "popular", "adversarial")
MULTI7 = ["both", "both_m2mean", "both_m1min", "both_gt", "ce"]
SINGLE7 = ["single_cnt", "single_exp"]
NAMES = {"both": "b (M2-Min)", "both_m2mean": "M2-Mean", "both_m1min": "M1-Min", "both_gt": "GT", "ce": "CE SFT",
         "single_cnt": "단일 SFT (문항 수 일치)*", "single_exp": "단일 SFT (노출 일치)"}
RETRAIN_MISMATCH = {("qwen7b", 1, "single_cnt")}   # retrain_check: ∀ AUC 차이 > .005 → "재학습한 학생" 표시 (general_ability.md 2절)


def subjects() -> list[tuple[str, int | None, str]]:
    s = [("qwen7b", None, "vanilla")] + [("qwen7b", 1, v) for v in MULTI7 + SINGLE7]
    for t in ("qwen3b", "internvl8b"):
        s += [(t, None, "vanilla")] + [(t, S, "both") for S in (1, 2, 3)]
    return s


def path(tag, S, v) -> str:
    return f"{RAW}/pope_e1_{tag}_vanilla.csv" if v == "vanilla" else f"{RAW}/pope_e1_{tag}_s{S}_{v}.csv"


def verify_committed(doc="docs/general_ability.md") -> str:
    log = subprocess.run(["git", "log", "-1", "--format=%h %ci", "--", doc], capture_output=True, text=True).stdout.strip()
    if not log:
        raise SystemExit(f"{doc} 가 커밋되지 않았다.")
    diff = subprocess.run(["git", "diff", "HEAD", "--", doc], capture_output=True, text=True).stdout
    if "P17" in diff:
        raise SystemExit(f"{doc} 의 예측이 커밋 뒤 바뀌었다.")
    return log


def wauc(y: np.ndarray, m: np.ndarray, w: np.ndarray) -> float:
    """가중 AUC: P(m_양성 > m_음성) + 0.5·P(같음), 문항 가중치 w."""
    u, inv = np.unique(m, return_inverse=True)
    wp = np.bincount(inv, weights=w * y, minlength=len(u))
    wn = np.bincount(inv, weights=w * ~y, minlength=len(u))
    below = np.cumsum(wn) - wn
    return float((wp * (below + 0.5 * wn)).sum() / (wp.sum() * wn.sum()))


def metrics(y: np.ndarray, m: np.ndarray, w: np.ndarray | None = None) -> dict:
    """y: 정답 Yes(bool), m: 점수, w: 문항 가중치(재추출 횟수)."""
    w = np.ones(len(y)) if w is None else w
    p = m > 0
    tp, fp, fn = (w * (p & y)).sum(), (w * (p & ~y)).sum(), (w * (~p & y)).sum()
    n = w.sum()
    f1 = 2 * tp / max(2 * tp + fp + fn, 1e-12)
    return dict(f1=100 * f1, acc=100 * (w * (p == y)).sum() / n, yes=100 * (w * p).sum() / n,
                auc=wauc(y, m, w))


def split_avg(Q: pd.DataFrame, m: np.ndarray, w: np.ndarray | None = None) -> dict:
    out = {}
    for sp in SPLITS:
        ix = (Q.category == sp).to_numpy()
        r = metrics(Q.yes.to_numpy()[ix], m[ix], None if w is None else w[ix])
        out.update({f"{k}_{sp}": v for k, v in r.items()})
    for k in ("f1", "acc", "yes", "auc"):
        out[k] = float(np.mean([out[f"{k}_{sp}"] for sp in SPLITS]))
    return out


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
    Qall = pd.DataFrame(read_jsonl("data/pope/pope.jsonl"))
    Qall["yes"], Qall["img"] = Qall.answer == "Yes", Qall.image_ids.str[0]
    say(f"문항 {len(Qall)}, 학습 사진과 겹침 {int(Qall.in_train_any.sum())}, 분할별 Yes/No:",
        Qall.groupby("category").yes.agg(["sum", "count"]).to_dict("index"))
    M = {}
    for t, S, v in subjects():
        d = pd.read_csv(path(t, S, v)).drop_duplicates("qid").set_index("qid")
        M[(t, S, v)] = d.m.loc[Qall.qid].to_numpy(float)
    rng = np.random.default_rng(a.seed)
    rows, drows = [], []
    for subset, keep in (("주 (겹침 제외)", ~Qall.in_train_any.to_numpy(bool)), ("전체", np.ones(len(Qall), bool))):
        Q = Qall[keep].reset_index(drop=True)
        imgs = Q.img.unique()
        img_ix = pd.Index(imgs).get_indexer(Q.img)
        for t, S, v in subjects():
            r = split_avg(Q, M[(t, S, v)][keep])
            rows.append(dict(subset=subset, backbone=t, seed=S, model=v, **r))
        # 사진 단위 재추출: 백본마다 같은 가중치로 학생 − 바닐라
        W = [np.bincount(rng.integers(0, len(imgs), len(imgs)), minlength=len(imgs))[img_ix].astype(float) for _ in range(a.nb)]
        for t in ("qwen7b", "qwen3b", "internvl8b"):
            van = M[(t, None, "vanilla")][keep]
            bv = [split_avg(Q, van, w) for w in W]
            for (tt, S, v) in subjects():
                if tt != t or v == "vanilla":
                    continue
                st = M[(t, S, v)][keep]
                est_s, est_v = split_avg(Q, st), split_avg(Q, van)
                bs = [split_avg(Q, st, w) for w in W]
                out = dict(subset=subset, backbone=t, seed=S, model=v)
                for k in ("f1", "acc", "yes", "auc"):
                    dd = np.array([b[k] - c[k] for b, c in zip(bs, bv)])
                    out.update({f"d_{k}": est_s[k] - est_v[k], f"d_{k}_lo": np.percentile(dd, 2.5), f"d_{k}_hi": np.percentile(dd, 97.5)})
                drows.append(out)
    T, D = pd.DataFrame(rows), pd.DataFrame(drows)
    T.to_csv(f"{OUT}/metrics.csv", index=False)
    D.to_csv(f"{OUT}/diffs.csv", index=False)
    lab = lambda r: f"{r.backbone} {'바닐라' if r.model == 'vanilla' else NAMES.get(r.model, r.model)}{'' if pd.isna(r.seed) else f' s{int(r.seed)}'}"  # noqa: E731
    for subset in ("주 (겹침 제외)", "전체"):
        t = T[T.subset == subset].copy()
        t.index = [lab(r) for r in t.itertuples()]
        say(f"\n######## {subset}: F1 / 정확도 / Yes 비율 (%) / AUC, 세 분할 평균과 분할별 F1")
        say(t[["f1", "acc", "yes", "auc", "f1_random", "f1_popular", "f1_adversarial"]].round(3).to_string())
        d = D[D.subset == subset].copy()
        d.index = [lab(r) for r in d.itertuples()]
        say(f"\n######## {subset}: 학생 − 바닐라 [사진 단위 95% CI]")
        for r in d.itertuples():
            say(f"{r.Index:40s} F1 {r.d_f1:+.2f} [{r.d_f1_lo:+.2f}, {r.d_f1_hi:+.2f}] | AUC {r.d_auc:+.4f} [{r.d_auc_lo:+.4f}, {r.d_auc_hi:+.4f}]"
                f" | Yes {r.d_yes:+.2f} [{r.d_yes_lo:+.2f}, {r.d_yes_hi:+.2f}]")
    say("\n* 재학습 재현 점검에서 ∀ AUC 차이가 .005를 넘은 학생 (retrain_check). 이 행은 '재학습한 학생'의 결과다.")

    d = D[D.subset == "주 (겹침 제외)"]
    multi = d[d.model.isin(MULTI7) & ((d.backbone == "qwen7b") | (d.model == "both"))]
    say("\n######## 사전 예측 판정 (general_ability.md 5절, 주 부분집합)")
    n170 = int((multi.d_f1.abs() <= 2).sum())
    say(f"P170 보존: F1 차이 ±2점 안 {n170}/{len(multi)}개. 밖:",
        [f"{r.backbone} {r.model} s{r.seed} {r.d_f1:+.2f}" for r in multi.itertuples() if abs(r.d_f1) > 2] or "없음",
        "->", "맞음" if n170 == len(multi) else f"틀림 ({len(multi) - n170}개 밖)")
    n171 = int((multi.d_auc >= -0.01).sum())
    say(f"P171 판별력: AUC가 .01 넘게 낮지 않음 {n171}/{len(multi)}개 ->", "맞음" if n171 == len(multi) else "틀림")
    sg = d[d.model.isin(SINGLE7)]
    say("P172 단일 SFT Yes 쏠림:", {r.model: f"{r.d_yes:+.2f} [{r.d_yes_lo:+.2f}, {r.d_yes_hi:+.2f}]" for r in sg.itertuples()}, "->",
        "맞음" if (sg.d_yes_lo > 0).all() else "틀림")
    bb = d[d.model == "both"]
    say("P173 b Yes 비율 ≤ 바닐라:", {f"{r.backbone} s{r.seed}": round(r.d_yes, 2) for r in bb.itertuples()}, "->",
        "맞음" if (bb.d_yes <= 0).all() else f"틀림 ({int((bb.d_yes <= 0).sum())}/{len(bb)}개만 충족)")
    tv = T[(T.subset == "주 (겹침 제외)") & (T.model == "vanilla")]
    o = {r.backbone: (round(r.f1_random, 2), round(r.f1_popular, 2), round(r.f1_adversarial, 2)) for r in tv.itertuples()}
    say("P174 F1 random > popular > adversarial (바닐라):", o, "->",
        "맞음" if all(x[0] > x[1] > x[2] for x in o.values()) else "틀림")
    Path(f"{OUT}/pope.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
