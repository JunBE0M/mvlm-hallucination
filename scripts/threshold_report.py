"""임계값·거짓 Yes 통합 보고 (사후 정리, 새 예측 없음). 레포 루트에서:
    python scripts/threshold_report.py [out_dir]   # 기본 results/coco2017_custom/analysis/threshold

판별력(∀ AUC, γ)과 판정(임계값 0, COCO val 에서 고른 임계값)을 나눠 한 표로 모은다. 숫자는 모두 원자료 csv 에서 다시 계산하고,
기존 분석 출력(metrics_qwen7b.csv)과 b_controls.md 14절의 값과 대조해 불일치를 적는다.
대상: Qwen2.5-VL-7B, 학생은 학습 seed 1 체크포인트 (모든 학생이 있는 조합).
기존 함수: src.bench_mih (metrics, find_methods, load_questions), src.bench_common.find_methods, scripts/openimages_analysis (best_threshold, load)
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from openimages_analysis import best_threshold  # noqa: E402
from openimages_analysis import load as oi_load  # noqa: E402
from src import bench_common as BC  # noqa: E402
from src import bench_live as BL  # noqa: E402
from src import bench_mih as BM  # noqa: E402
from src import bench_vhs as BV  # noqa: E402

TAG = "qwen7b"
STU = {"바닐라": None, "단일 SFT (문항 수 일치)": "single_cnt", "단일 SFT (노출 일치)": "single_exp", "M2-Mean 학생": "both_m2mean",
       "M1-Mean 학생": "both_m1mean", "M2-Min 학생 (b)": "both", "M1-Min 학생": "both_m1min", "GT 학생": "both_gt", "CE SFT": "ce"}
R = "results/coco2017_custom/raw"
COCO_SETS = {"COCO test": "test", "COCO test_extN": "test_extN", "COCO test_unseen": "test_unseen"}
# b_controls.md 14절의 표 (∀ AUC test / 큰 N / 처음 보는 클래스, ∀ 정확도 % 임계값 0 → val 임계값 test / 큰 N / 처음 보는 클래스)
DOC14 = {"바닐라": ((.748, .608, .715), ((68.2, 66.2), (55.8, 56.8), (65.2, 64.2))),
         "단일 SFT (문항 수 일치)": ((.728, .592, .712), None),
         "단일 SFT (노출 일치)": ((.768, .621, .726), ((62.7, 69.5), (55.7, 57.3), (61.3, 67.8))),
         "M2-Mean 학생": ((.792, .626, .736), ((71.9, 72.5), (60.8, 59.3), (70.8, 70.2))),
         "M1-Mean 학생": ((.814, .639, .805), ((73.2, 73.4), (60.7, 60.5), (67.8, 68.0))),
         "M2-Min 학생 (b)": ((.917, .868, .909), ((78.5, 84.1), (66.7, 77.5), (78.2, 81.5))),
         "M1-Min 학생": ((.971, .942, .970), ((87.1, 91.4), (83.2, 85.8), (85.8, 88.5))),
         "CE SFT": ((.968, .942, .968), ((90.4, 90.4), (87.8, 86.5), (92.0, 89.0))),
         "GT 학생": ((.968, .943, .972), ((91.1, 91.0), (87.3, 87.0), (93.0, 92.2)))}


def rd(p):
    return pd.read_csv(p).drop_duplicates("qid").set_index("qid")["m"].astype(float)


def coco_path(split, v):
    return f"{R}/vanilla/coco2017_s1_e1_{split}_{TAG}.csv" if v is None else f"{R}/b/coco2017_s1_B_e1_{split}_{TAG}_{v}.csv"


def coco_q(split):
    return pd.DataFrame([json.loads(l) for l in open(f"data/splits/coco2017_seed1/{split}.jsonl")]).set_index("qid")


def judge_metrics(m, yes, t):
    m, yes = np.asarray(m, float), np.asarray(yes, bool)
    pred = m > t
    hit, fy = pred[yes].mean(), pred[~yes].mean()
    return dict(acc=(pred == yes).mean(), bacc=(hit + 1 - fy) / 2, hit=hit, fy=fy)


def gamma_pairs(Q, m):
    """∀ 최소 쌍 Δ 의 γ (그 표에 있는 N 모두)"""
    f = Q[Q.qtype.str.startswith("forall")].assign(m=m)
    P = f.pivot_table(index=["pair_id", "N"], columns="qtype", values="m").dropna().reset_index()
    P["d"] = P.forall_yes - P.forall_no
    mu = P.groupby("N").d.mean()
    return np.nan if (mu <= 0).any() else float(-np.polyfit(np.log(mu.index), np.log(mu.values), 1)[0])


def run(out):
    os.makedirs(out, exist_ok=True)
    rows, notes = [], []
    # 임계값: COCO val (seed 1) 의 ∀·∃ 합친 균형 정확도 최대 (b_controls.md 12절 '전역' 규칙)
    Qv = coco_q("val")
    thr = {}
    for name, v in STU.items():
        p = coco_path("val", v)
        if os.path.exists(p):
            m = rd(p).reindex(Qv.index)
            thr[name] = best_threshold(m.to_numpy(), (Qv.answer == "Yes").to_numpy())
        else:
            notes.append(f"val 결과 없음: {name} -> val 임계값 열은 비움")
    # COCO
    Qt = coco_q("test")
    for set_name, split in COCO_SETS.items():
        Q = coco_q(split)
        for name, v in STU.items():
            p = coco_path(split, v)
            if not os.path.exists(p):
                notes.append(f"결과 없음: {set_name} {name}")
                continue
            m = rd(p).reindex(Q.index)
            fa = Q.qtype.str.startswith("forall")
            yes = (Q.answer == "Yes")[fa]
            r = dict(set=set_name, method=name, n=int(fa.sum()), auc=BM.auc(m[fa], yes))
            if split == "test_extN":       # γ 는 test (N 2–8) 와 합친 N 2–14
                mt = rd(coco_path("test", v)).reindex(Qt.index)
                r["gamma"] = gamma_pairs(pd.concat([Qt, Q]), pd.concat([mt, m]))
            else:
                r["gamma"] = gamma_pairs(Q, m)
            r.update({f"{k}_0": x for k, x in judge_metrics(m[fa], yes, 0.0).items()})
            if name in thr:
                r["thr"] = thr[name]
                r.update({f"{k}_v": x for k, x in judge_metrics(m[fa], yes, thr[name]).items()})
            rows.append(r)
    # MIHBench
    Qm = BM.load_questions(f"{BM.OUT_DIR}/{BM.QFILE}")
    Mm = BM.find_methods("results/mihbench/raw", TAG)
    old = pd.read_csv(f"results/mihbench/analysis/metrics_{TAG}.csv")
    for sub in BM.SUBSETS:
        Q = Qm if sub == "official" else Qm[Qm[sub].astype(bool)]
        for name in STU:
            if name not in Mm:
                continue
            m, yes = Mm[name].reindex(Q.index), (Q.answer == "Yes")
            r = dict(set=f"MIHBench {sub}", method=name, n=len(Q), auc=BM.auc(m, yes), gamma=np.nan)
            r.update({f"{k}_0": x for k, x in judge_metrics(m, yes, 0.0).items()})
            if name in thr:
                r["thr"] = thr[name]
                r.update({f"{k}_v": x for k, x in judge_metrics(m, yes, thr[name]).items()})
            rows.append(r)
            ref = BM.metrics(m, yes)
            for k in ("acc", "bacc", "fy", "hit", "auc"):
                o = old[(old.subset == sub) & (old.method == name) & (old.metric == k)]
                if len(o) and not np.isclose(o.value.iloc[0], ref[k], atol=1e-9):
                    notes.append(f"불일치 MIHBench {sub} {name} {k}: 기존 {o.value.iloc[0]:.6f} 대 다시 계산 {ref[k]:.6f}")
                elif not len(o):
                    notes.append(f"기존 출력에 없음: MIHBench {sub} {name} {k}")
    # VHS, LIVE
    for bench, mod, prefix, sub_of in (("Visual Haystacks", BV, "vhs", {"forall_all": lambda Q: Q[Q.family == "forall"]}),
                                       ("LIVE", BL, "live", {"forall": lambda Q: Q[Q.family == "forall"]})):
        Q0 = pd.DataFrame([json.loads(l) for l in open(Path(mod.OUT_DIR) / mod.QFILE)]).set_index("qid")
        M = BC.find_methods(f"results/{prefix}/raw", TAG, prefix)
        old = pd.read_csv(f"results/{prefix}/analysis/metrics_{TAG}.csv")
        for sub, f in sub_of.items():
            Q = f(Q0)
            for name in STU:
                if name not in M:
                    continue
                m, yes = M[name].reindex(Q.index), (Q.answer == "Yes")
                r = dict(set=f"{bench} ∀", method=name, n=len(Q), auc=BM.auc(m, yes), gamma=np.nan)
                r.update({f"{k}_0": x for k, x in judge_metrics(m, yes, 0.0).items()})
                if name in thr:
                    r["thr"] = thr[name]
                    r.update({f"{k}_v": x for k, x in judge_metrics(m, yes, thr[name]).items()})
                rows.append(r)
                ref = BM.metrics(m, yes)
                for k in ("acc", "bacc", "fy", "hit", "auc"):
                    o = old[(old.subset == sub) & (old.method == name) & (old.metric == k)]
                    if len(o) and not np.isclose(o.value.iloc[0], ref[k], atol=1e-9):
                        notes.append(f"불일치 {bench} {sub} {name} {k}: 기존 {o.value.iloc[0]:.6f} 대 다시 계산 {ref[k]:.6f}")
                    elif not len(o):
                        notes.append(f"기존 출력에 없음: {bench} {sub} {name} {k}")
    # Open Images (바닐라, b, M2-Mean. 문항 seed 3개 합침, 학생은 학습 seed 1)
    for name, st in (("바닐라", None), ("M2-Min 학생 (b)", "both"), ("M2-Mean 학생", "both_m2mean")):
        D = pd.concat([oi_load(S, TAG, st, "results/openimages/raw", "data/openimages") for S in (1, 2, 3)], ignore_index=True)
        D = D[(D.qform == "all") & (D.role == "main")]
        r = dict(set="Open Images ∀ (All)", method=name, n=len(D), auc=BM.auc(D.m, D.yes))
        P = D.pivot_table(index=["seed", "pol_pair", "N"], columns="yes", values="m").dropna().reset_index()
        mu = (P[True] - P[False]).groupby(P.N).mean()
        r["gamma"] = float(-np.polyfit(np.log(mu.index), np.log(mu.values), 1)[0]) if (mu > 0).all() else np.nan
        r.update({f"{k}_0": x for k, x in judge_metrics(D.m, D.yes, 0.0).items()})
        if name in thr:
            r["thr"] = thr[name]
            r.update({f"{k}_v": x for k, x in judge_metrics(D.m, D.yes, thr[name]).items()})
        rows.append(r)
    T = pd.DataFrame(rows)
    T.to_csv(f"{out}/threshold_table.csv", index=False)
    # b_controls.md 14절과 대조 (AUC 소수 셋째 자리, 정확도 % 소수 첫째 자리)
    for name, (aucs, accs) in DOC14.items():
        for i, s in enumerate(COCO_SETS):
            r = T[(T.set == s) & (T.method == name)]
            if not len(r):
                notes.append(f"대조 불가 (결과 없음): b_controls 14절 {s} {name}")
                continue
            r = r.iloc[0]
            if abs(round(r.auc, 3) - aucs[i]) > 0.0011:
                notes.append(f"불일치 b_controls 14절 {s} {name} ∀ AUC: 문서 {aucs[i]:.3f} 대 다시 계산 {r.auc:.4f}")
            if accs:
                for j, col in enumerate(("acc_0", "acc_v")):
                    if col in r and pd.notna(r[col]) and abs(round(100 * r[col], 1) - accs[i][j]) > 0.11:
                        notes.append(f"불일치 b_controls 14절 {s} {name} ∀ 정확도 ({'임계값 0' if j == 0 else 'val 임계값'}): "
                                     f"문서 {accs[i][j]:.1f} 대 다시 계산 {100 * r[col]:.1f}")
    # MIHBench single_cx: b 의 거짓 Yes 가 어디서 오는가
    sc = Qm[Qm.single_cx.astype(bool)]
    no = sc[sc.answer == "No"]
    br = []
    for name in ("바닐라", "M2-Min 학생 (b)", "M1-Min 학생", "CE SFT"):
        m = Mm[name].reindex(no.index)
        for col in ("cls_group", "N"):
            for g, ix in no.groupby(col).groups.items():
                br.append(dict(method=name, by=col, group=str(g), n=len(ix), fy=float((m.loc[ix] > 0).mean())))
        pos = no.absent_positions.str[0]
        for g, ix in no.groupby(pos).groups.items():
            br.append(dict(method=name, by="반례 자리", group=str(g), n=len(ix), fy=float((m.loc[ix] > 0).mean())))
    Bk = pd.DataFrame(br)
    Bk.to_csv(f"{out}/mih_single_cx_false_yes.csv", index=False)
    write_md(T, Bk, notes, thr, out)


def write_md(T, Bk, notes, thr, out):
    f = lambda x, p=3: "—" if pd.isna(x) else f"{x:.{p}f}"  # noqa: E731
    pc = lambda x: "—" if pd.isna(x) else f"{100 * x:.1f}"  # noqa: E731
    L = ["# 임계값·거짓 Yes 통합 표 (사후 정리, 새 예측 없음)", "",
         "- 생성: `python scripts/threshold_report.py` (원자료 csv에서 다시 계산). 대상 Qwen2.5-VL-7B, 학생은 학습 seed 1 체크포인트.",
         "- 판별력: ∀ AUC, γ (∀ 최소 쌍 Δ. COCO test는 N 2–8, test_extN은 test와 합친 N 2–14, Open Images는 N 2–8. 최소 쌍이 없는 세트는 —).",
         "- 판정: 임계값 0, 그리고 COCO val (seed 1)의 ∀·∃ 합친 균형 정확도가 최대인 임계값 (`b_controls.md` 12절 전역 규칙)을 그대로 옮긴 값. 균형 정확도 / 적중 / 거짓 Yes (%).",
         "- MIHBench·Visual Haystacks·LIVE·Open Images에는 임계값을 다시 고르지 않는다. COCO val에서 고른 값을 옮겼을 때 어떻게 되는지를 보는 표다.", "",
         "## 1. COCO val 임계값", "", "| 방법 | 임계값 |", "|---|---|"]
    L += [f"| {k} | {v:+.2f} |" for k, v in thr.items()]
    for s in T.set.unique():
        L += ["", f"## {s}", "", "| 방법 | n | ∀ AUC | γ | 임계값 0: 균형 정확도 / 적중 / 거짓 Yes | val 임계값: 균형 정확도 / 적중 / 거짓 Yes |", "|---|---|---|---|---|---|"]
        for _, r in T[T.set == s].iterrows():
            L.append(f"| {r.method} | {r.n} | {f(r.auc)} | {f(r.gamma, 2)} | {pc(r.bacc_0)} / {pc(r.hit_0)} / {pc(r.fy_0)} | "
                     f"{pc(r.get('bacc_v'))} / {pc(r.get('hit_v'))} / {pc(r.get('fy_v'))} |")
    L += ["", "## MIHBench single_cx: 정답 No 문항의 거짓 Yes (%) 를 나눈 것", "",
          "single_cx의 No는 모두 반례 한 장(k = 1)이다. `results/mihbench/analysis/k_check`에서 k = 1은 바닐라도 Yes 비율이 가장 높은 묶음이다 (label_consistent, 7B 12.8%).", ""]
    for by in Bk.by.unique():
        sub = Bk[Bk.by == by]
        piv = sub.pivot_table(index="group", columns="method", values="fy")
        n = sub.groupby("group").n.first()
        L += [f"**{by}**", "", "| " + by + " | n | " + " | ".join(piv.columns) + " |", "|---" * (len(piv.columns) + 2) + "|"]
        L += [f"| {g} | {n[g]} | " + " | ".join(pc(piv.loc[g, c]) for c in piv.columns) + " |" for g in piv.index]
        L.append("")
    g = lambda s_, m_, c: T[(T.set == s_) & (T.method == m_)].iloc[0][c]  # noqa: E731
    b, v = "M2-Min 학생 (b)", "바닐라"
    fy_b, fy_v = Bk[(Bk.by == "N") & (Bk.method == b)].fy.iloc[0], Bk[(Bk.by == "N") & (Bk.method == v)].fy.iloc[0]
    L += ["## 요약: 판별력은 옮겨지지만 임계값은 옮겨지지 않는다 (사후 정리)", "",
          f"- **판별력(∀ AUC)은 출처를 넘어 오른다.** b − 바닐라: COCO test {g('COCO test', b, 'auc') - g('COCO test', v, 'auc'):+.3f}, "
          f"MIHBench single_cx {g('MIHBench single_cx', b, 'auc') - g('MIHBench single_cx', v, 'auc'):+.3f}, "
          f"Visual Haystacks {g('Visual Haystacks ∀', b, 'auc') - g('Visual Haystacks ∀', v, 'auc'):+.3f}, "
          f"Open Images {g('Open Images ∀ (All)', b, 'auc') - g('Open Images ∀ (All)', v, 'auc'):+.3f}.",
          f"- **판정(임계값)은 옮겨지지 않는다.** COCO val에서 고른 b의 임계값({thr[b]:+.2f})은 COCO test의 균형 정확도를 "
          f"{100 * g('COCO test', b, 'bacc_0'):.1f} → {100 * g('COCO test', b, 'bacc_v'):.1f}로 올린다. 그런데 MIHBench single_cx에서는 "
          f"{100 * g('MIHBench single_cx', b, 'bacc_0'):.1f} → {100 * g('MIHBench single_cx', b, 'bacc_v'):.1f} (거짓 Yes {100 * g('MIHBench single_cx', b, 'fy_v'):.1f}%)로, "
          f"Open Images에서는 {100 * g('Open Images ∀ (All)', b, 'bacc_0'):.1f} → {100 * g('Open Images ∀ (All)', b, 'bacc_v'):.1f}로 내린다. "
          f"Visual Haystacks에서는 모든 방법이 임계값 0에서 ∀ 적중 5% 안팎이라 (점수 전체가 아래로 옮겨 감), 같은 임계값을 옮겨도 조금밖에 오르지 않는다.",
          f"- **MIHBench single_cx의 거짓 Yes 증가**: 바닐라 {100 * fy_v:.1f}% → b {100 * fy_b:.1f}% ({100 * (fy_b - fy_v):+.1f}%p. 리뷰어가 적은 +14%p는 원자료로 다시 계산하면 이 값이다). "
          "정답 라벨로 학습한 CE·GT는 더 크다 (위 표). 늘어난 거짓 Yes는 모두 반례가 한 장(k = 1)인 문항에서 나온다. k = 1은 바닐라에서도 거짓 Yes가 가장 많은 묶음이다 (k_check). "
          "클래스 묶음으로는 우리 학습 클래스 밖(other)에서, 자리로는 둘째·셋째 자리에서 증가가 크다 (위 분해 표).",
          "- 정리: 학생은 순위(판별력)를 고치지만, 점수의 기준점은 학습 분포(COCO 문항의 Yes·No 비율과 난이도)에 맞춰진 것으로 보인다 (이 표로는 원인을 가르지 못한다). "
          "다른 출처에 쓰려면 그 출처의 소량 검증 자료로 임계값을 다시 정해야 한다. 이 표에서 임계값을 다시 고르지 않은 것은 그 정도를 보이기 위해서다.",
          "- 규칙 차이 주의: `external_benchmarks.md` C04의 '규칙 C' (VHs 바닐라 52.4 → 63.9)는 이 표의 'COCO val ∀·∃ 합친 전역 임계값'과 다른 규칙이라 값이 다르다 (원자료 불일치가 아님).", ""]
    L += ["## 원자료와 문서의 대조", ""]
    L += [f"- {x}" for x in notes] if notes else ["- 불일치 없음. 대조한 것: MIHBench 세 부분집합·VHs·LIVE의 기존 `metrics_qwen7b.csv` (acc, bacc, fy, hit, auc, 방법마다), "
                                                   "`b_controls.md` 14절의 ∀ AUC (세 세트 × 학생 9개)와 ∀ 정확도 (임계값 0 → val 임계값, 학생 8개)."]
    for p in (f"{out}/threshold_report.md", "results/coco2017_custom/analysis/threshold_report.md"):
        open(p, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "results/coco2017_custom/analysis/threshold")
