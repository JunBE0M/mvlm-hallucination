"""results/{vhs,live}/analysis/*.csv -> 결과표 md 조각 (손으로 옮기지 않기 위해). 저장소 루트에서 실행."""
import pandas as pd

ORDER = ["바닐라", "DAB α=0.1", "DAB α=0.5", "m1-평균", "m1-규칙", "단일 SFT (문항 수 일치)", "단일 SFT (노출 일치)",
         "M1-Mean 학생", "M2-Mean 학생", "M2-Min 학생 (b)", "CE SFT", "GT 학생", "M1-Min 학생"]
SHOW = {"m1-규칙": "사진별 분해 (m1)", "m1-평균": "사진별 분해 (평균)", "M2-Min 학생 (b)": "b (M2-Min 학생)"}


def nm(k):
    return SHOW.get(k, k)


def load(b):
    a = f"results/{b}/analysis"
    return (pd.read_csv(f"{a}/metrics_qwen7b.csv"), pd.read_csv(f"{a}/diff_qwen7b.csv"),
            pd.read_csv(f"{a}/dist_qwen7b.csv"), pd.read_csv(f"{a}/errors_qwen7b.csv"),
            pd.read_csv(f"{a}/correction_qwen7b.csv"))


def v(M, s, k, mt, pct=False, ci=False):
    r = M[(M.subset == s) & (M.method == k) & (M.metric == mt)]
    if r.empty:
        return "—"
    r = r.iloc[0]
    if pct:
        t = f"{r.value * 100:.1f}"
        return t + (f" [{r.lo * 100:.1f}, {r.hi * 100:.1f}]" if ci else "")
    t = f"{r.value:.3f}".replace("0.", ".", 1)
    return t + (f" [{r.lo:.3f}, {r.hi:.3f}]".replace("0.", ".") if ci else "")


def d(D, s, k, ref, mt="auc"):
    r = D[(D.subset == s) & (D.method == k) & (D.ref == ref) & (D.metric == mt)]
    if r.empty:
        return "—"
    r = r.iloc[0]
    f = lambda x: (f"{x:+.3f}").replace("0.", ".", 1).replace("-", "−")  # noqa: E731
    return f"{f(r['diff'])} [{f(r.lo)}, {f(r.hi)}]"


def methods(M):
    have = set(M.method)
    return [k for k in ORDER if k in have]


def vhs():
    M, D, S, E, C = load("vhs")
    ks = methods(M)
    out = ["### 14-a. N별 AUC", "| 방법 | ∀ N=5 | ∀ N=10 | ∀ N=20 | ∀ 전체 [CI] | ∃ N=5 | ∃ N=10 | ∃ N=20 | ∃ 전체 [CI] |",
           "|---|---|---|---|---|---|---|---|---|"]
    for k in ks:
        out.append(f"| {nm(k)} | " + " | ".join(
            [v(M, f"forall_N{n}", k, "auc") for n in (5, 10, 20)] + [v(M, "forall_all", k, "auc", ci=True)]
            + [v(M, f"exists_N{n}", k, "auc") for n in (5, 10, 20)] + [v(M, "exists_all", k, "auc", ci=True)]) + " |")
    out += ["", "### 14-b. 임계값 0 지표 (N 합침, %)",
            "| 방법 | ∀ 균형 정확도 | ∀ 거짓 Yes | ∀ 적중 [CI] | ∃ 균형 정확도 | ∃ 거짓 Yes | ∃ 적중 |", "|---|---|---|---|---|---|---|"]
    for k in ks:
        out.append(f"| {nm(k)} | {v(M, 'forall_all', k, 'bacc', True)} | {v(M, 'forall_all', k, 'fy', True)} | "
                   f"{v(M, 'forall_all', k, 'hit', True, True)} | {v(M, 'exists_all', k, 'bacc', True)} | "
                   f"{v(M, 'exists_all', k, 'fy', True)} | {v(M, 'exists_all', k, 'hit', True)} |")
    out += ["", "### 14-c. 짝지은 AUC 차이 [95% CI] (N 합침)",
            "| 방법 | ∀: 방법 − 바닐라 | ∃: 방법 − 바닐라 | ∀: 방법 − M1-Min 학생 | ∃: 방법 − M1-Min 학생 |", "|---|---|---|---|---|"]
    for k in ks:
        if k == "바닐라":
            continue
        out.append(f"| {nm(k)} | {d(D, 'forall_all', k, '바닐라')} | {d(D, 'exists_all', k, '바닐라')} | "
                   f"{d(D, 'forall_all', k, 'M1-Min 학생') if k != 'M1-Min 학생' else '—'} | "
                   f"{d(D, 'exists_all', k, 'M1-Min 학생') if k != 'M1-Min 학생' else '—'} |")
    out += ["", "N별 짝지은 AUC 차이 (방법 − 바닐라, N=5 / 10 / 20)", "| 방법 | ∀ | ∃ |", "|---|---|---|"]
    for k in ("m1-규칙", "M1-Min 학생", "M2-Min 학생 (b)", "CE SFT", "GT 학생", "M1-Mean 학생"):
        out.append(f"| {nm(k)} | " + " / ".join(d(D, f"forall_N{n}", k, "바닐라") for n in (5, 10, 20)) + " | "
                   + " / ".join(d(D, f"exists_N{n}", k, "바닐라") for n in (5, 10, 20)) + " |")
    out += ["", "### 14-d. 정답별 점수 중앙값 (m > 0 비율), N 합침", "| 방법 | ∀ 정답 Yes | ∀ 정답 No | ∃ 정답 Yes | ∃ 정답 No |",
            "|---|---|---|---|---|"]
    for k in ks:
        g = lambda s, a: S[(S.subset == s) & (S.method == k) & (S.answer == a)].iloc[0]  # noqa: E731
        f = lambda r: f"{r.q50:+.2f} ({r.p_pos * 100:.0f}%)".replace("-", "−")  # noqa: E731
        out.append(f"| {nm(k)} | {f(g('forall_all', 'Yes'))} | {f(g('forall_all', 'No'))} | {f(g('exists_all', 'Yes'))} | {f(g('exists_all', 'No'))} |")
    out += err_corr(E, C, ["forall_all", "exists_all"], ks, "14-e")
    return "\n".join(out)


def err_corr(E, C, subs, ks, sec):
    out = ["", f"### {sec}. 오류 분해와 교정률", "바닐라 정오 × 사진별 분해 정오 (문항 수, 괄호는 정답 Yes / No)",
           "| 부분집합 | A 둘 다 맞음 | B 바닐라만 틀림 | C 둘 다 틀림 | D 바닐라만 맞음 |", "|---|---|---|---|---|"]
    for s in subs:
        e = E[E.subset == s].set_index("cat")
        out.append(f"| {s} | " + " | ".join(f"{int(e.loc[c].n):,} ({int(e.loc[c].n_yes)} / {int(e.loc[c].n_no)})" for c in "ABCD") + " |")
    out += ["", "교정률·손상률 (%). B·C 안에서 그 방법이 맞힌 비율, 손상률 = 바닐라가 맞힌 문항 가운데 틀린 비율",
            "| 방법 | " + " | ".join(f"{s} B 교정 / C 교정 / 손상" for s in subs) + " |", "|---|" + "---|" * len(subs)]
    for k in ks:
        if k == "바닐라":
            continue
        cells = []
        for s in subs:
            c = C[(C.subset == s) & (C.method == k)].set_index("metric")
            if c.empty:
                cells.append("—")
                continue
            cells.append(" / ".join(f"{c.loc[m].value * 100:.1f}" for m in ("fix_B", "fix_C", "damage")))
        out.append(f"| {nm(k)} | " + " | ".join(cells) + " |")
    return out


def live():
    M, D, S, E, C = load("live")
    ks = methods(M)
    out = ["### 15-a. AUC와 임계값 0 지표",
           "| 방법 | ∀ AUC [CI] | ∀ 균형 정확도 % | ∀ 적중 % | ∃ AUC [CI] | ∃ 균형 정확도 % | ∃ 적중 % | 한 장 AUC | 한 장 균형 정확도 % | 한 장 거짓 Yes % |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for k in ks:
        out.append(f"| {nm(k)} | {v(M, 'forall', k, 'auc', ci=True)} | {v(M, 'forall', k, 'bacc', True)} | {v(M, 'forall', k, 'hit', True)} | "
                   f"{v(M, 'exists', k, 'auc', ci=True)} | {v(M, 'exists', k, 'bacc', True)} | {v(M, 'exists', k, 'hit', True)} | "
                   f"{v(M, 'single', k, 'auc')} | {v(M, 'single', k, 'bacc', True)} | {v(M, 'single', k, 'fy', True)} |")
    out += ["", "- ∀·∃ 의 거짓 Yes (%): " + "; ".join(f"{nm(k)} {v(M, 'forall', k, 'fy', True)} / {v(M, 'exists', k, 'fy', True)}" for k in ks),
            "- objects 과제만 (∀ 1,484 / ∃ 1,482문항) AUC: " + "; ".join(f"{nm(k)} {v(M, 'forall_objects', k, 'auc')} / {v(M, 'exists_objects', k, 'auc')}" for k in ks),
            "", "### 15-b. 짝지은 차이 [95% CI] (방법 − 바닐라)",
            "| 방법 | ∀ AUC | ∀ 균형 정확도 | ∃ AUC | ∃ 균형 정확도 | 한 장 AUC | 한 장 균형 정확도 |", "|---|---|---|---|---|---|---|"]
    for k in ks:
        if k == "바닐라":
            continue
        out.append(f"| {nm(k)} | " + " | ".join(d(D, s, k, "바닐라", mt) for s in ("forall", "exists", "single") for mt in ("auc", "bacc")) + " |")
    out += ["", "### 15-c. 정답별 점수 중앙값 (m > 0 비율)", "| 방법 | ∀ Yes | ∀ No | ∃ Yes | ∃ No | 한 장 Yes | 한 장 No |", "|---|---|---|---|---|---|---|"]
    for k in ks:
        g = lambda s, a: S[(S.subset == s) & (S.method == k) & (S.answer == a)].iloc[0]  # noqa: E731
        f = lambda r: f"{r.q50:+.2f} ({r.p_pos * 100:.0f}%)".replace("-", "−")  # noqa: E731
        out.append(f"| {nm(k)} | " + " | ".join(f(g(s, a)) for s in ("forall", "exists", "single") for a in ("Yes", "No")) + " |")
    out += err_corr(E, C, ["forall", "exists", "single"], ks, "15-d")
    return "\n".join(out)


if __name__ == "__main__":
    print(vhs())
    print("\n\n=====LIVE=====\n")
    print(live())
