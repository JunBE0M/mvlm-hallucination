"""Visual Haystacks 추가 분석 그림 (vhs_extra.py 출력 사용). 레포 루트에서 실행 -> docs/figs/vhs/"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402

S = os.environ.get("OUT", "results/vhs/analysis/extra")
FIG = os.environ.get("FIG", "docs/figs/vhs")
os.makedirs(FIG, exist_ok=True)
for p in ("/System/Library/Fonts/Supplemental/AppleGothic.ttf", "/System/Library/Fonts/AppleSDGothicNeo.ttc"):
    try:
        font_manager.fontManager.addfont(p)
    except Exception:
        pass
plt.rcParams.update({"font.family": "AppleGothic", "axes.unicode_minus": False, "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9c9c9c",
                     "axes.labelcolor": "#333333", "xtick.color": "#555555", "ytick.color": "#555555"})
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"
GRAY, INK = "#9c9c9c", "#333333"
# 방법 -> (표시 이름, 색, 선 모양). MIHBench 그림과 같은 색 배정
SHOW = [("바닐라", "바닐라", BLUE, "-"), ("m1-규칙", "사진별 분해", ORANGE, "-"), ("M1-Mean 학생", "M1-Mean 학생", AQUA, (0, (4, 2))),
        ("M2-Min 학생 (b)", "b (M2-Min 학생)", YELLOW, (0, (1, 1.5))), ("CE SFT", "CE SFT", MAGENTA, (0, (6, 2, 1, 2))),
        ("M1-Min 학생", "M1-Min 학생", GREEN, "-")]
TH = pd.read_csv(f"{S}/val_thresholds.csv", index_col=0)
R = pd.read_csv(f"{S}/metrics.csv")
FAMS = [("forall_all", "∀ ALL (700문항: Yes 340 / No 360)"), ("exists_all", "∃ ANY (679문항: Yes 329 / No 350)")]


def auc_of(sub, k):
    return R[(R.subset == sub) & (R.method == k) & (R.metric == "auc")].value.iloc[0]


# ---------------------------------------------------------------- 그림 1: 점수 분포
for sub, title in FAMS:
    D = pd.read_csv(f"{S}/scores_{sub}.csv", index_col=0)
    yes = D.yes.astype(bool).to_numpy()
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.0))
    for ax, (k, nm, _, _) in zip(axes.ravel(), SHOW):
        x = D[k].to_numpy(float)
        lo, hi = np.percentile(x, [0.5, 99.5])
        bins = np.linspace(lo, hi, 36)
        ax.hist(x[yes], bins=bins, histtype="step", linewidth=2, color=BLUE, label="정답 Yes")
        ax.hist(x[~yes], bins=bins, histtype="step", linewidth=2, color=ORANGE, linestyle=(0, (4, 2)), label="정답 No")
        ax.axvline(0, color=INK, linewidth=1)
        ax.axvline(TH.loc[k, "A"], color=GRAY, linewidth=1.2, linestyle=(0, (2, 2)))
        ax.set_title(f"{nm}  (AUC {auc_of(sub, k):.3f})", fontsize=9.5)
        ax.set_xlabel("m = logit(Yes) - logit(No)")
        ax.grid(axis="y", color="#eeeeee", linewidth=0.8)
        ax.set_axisbelow(True)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.915), ncol=2, fontsize=9, frameon=False)
    fig.suptitle(f"Visual Haystacks {title}, Qwen2.5-VL-7B: 정답별 점수 분포\n"
                 "검은 실선 = 임계값 0, 회색 점선 = COCO val에서 고른 전역 임계값 (규칙 A)", fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    fig.savefig(f"{FIG}/score_dist_{sub.split('_')[0]}.png", dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------- 그림 2: ROC
def roc(x, y):
    t = np.sort(np.unique(x))[::-1]
    tpr = np.array([(x[y] >= v).mean() for v in t])
    fpr = np.array([(x[~y] >= v).mean() for v in t])
    return np.r_[0, fpr, 1], np.r_[0, tpr, 1]


fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.0))
for ax, (sub, title) in zip(axes, FAMS):
    D = pd.read_csv(f"{S}/scores_{sub}.csv", index_col=0)
    y = D.yes.astype(bool).to_numpy()
    ax.plot([0, 1], [0, 1], color="#dddddd", linewidth=1)
    for k, nm, c, ls in SHOW:
        x = D[k].to_numpy(float)
        f, t = roc(x, y)
        ax.plot(f, t, color=c, linestyle=ls, linewidth=2, label=f"{nm} ({auc_of(sub, k):.3f})")
        p0 = x > 0
        ax.plot(p0[~y].mean(), p0[y].mean(), "o", color=c, markersize=8, markeredgecolor="white", markeredgewidth=2)
        pc = x > D[f"thrC::{k}"].to_numpy(float)
        ax.plot(pc[~y].mean(), pc[y].mean(), "^", color=c, markersize=8, markeredgecolor="white", markeredgewidth=2)
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.set_xlabel("거짓 Yes 비율 (정답 No를 Yes로)")
    ax.set_ylabel("적중 (정답 Yes를 Yes로)")
    ax.set_title(title, fontsize=10)
    ax.grid(color="#eeeeee", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", fontsize=8, frameon=False, title="방법 (AUC)", title_fontsize=8)
fig.suptitle("Visual Haystacks ROC (Qwen2.5-VL-7B, N=5·10·20 합침). ● 임계값 0, ▲ COCO val 임계값 (규칙 C)", fontsize=10.5)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(f"{FIG}/roc.png", dpi=160)
plt.close(fig)

# ---------------------------------------------------------------- 그림 3: 사진 수별 AUC
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=True)
NS = [5, 10, 20]
for ax, (f, title) in zip(axes, (("forall", "∀ ALL"), ("exists", "∃ ANY"))):
    for k, nm, c, ls in SHOW:
        v = [R[(R.subset == f"{f}_N{n}") & (R.method == k) & (R.metric == "auc")].value.iloc[0] for n in NS]
        ax.plot(NS, v, color=c, linestyle=ls, linewidth=2, marker="o", markersize=8, markeredgecolor="white",
                markeredgewidth=2, label=nm)
    ax.set_xscale("log")
    ax.set_xticks(NS)
    ax.set_xticklabels([str(n) for n in NS])
    ax.minorticks_off()
    ax.set_xlabel("사진 수 N (로그 눈금)")
    ax.set_title(title, fontsize=10)
    ax.grid(color="#eeeeee", linewidth=0.8)
    ax.set_axisbelow(True)
axes[0].set_ylabel("AUC")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.9), ncol=6, fontsize=8.5, frameon=False)
fig.suptitle("Visual Haystacks: 사진 수별 AUC (Qwen2.5-VL-7B)", fontsize=10.5)
fig.tight_layout(rect=(0, 0, 1, 0.84))
fig.savefig(f"{FIG}/auc_by_n.png", dpi=160)
plt.close(fig)

# ---------------------------------------------------------------- 그림 4: Oracle 분해
O = pd.read_csv(f"{S}/oracle_scores.csv", index_col=0)
import json  # noqa: E402

Q = pd.DataFrame([json.loads(l) for l in open("data/vhs/quant.jsonl")]).set_index("qid").reindex(O.index)
yes = (Q.answer == "Yes").to_numpy()
fam = Q.family.to_numpy()
import sys  # noqa: E402

sys.path.insert(0, ".")
from src.bench_mih import auc  # noqa: E402

ROWS = [("⑤ 검색 없음(모든 사진) + 모델 판독 + 규칙", "사진별 판독, 조건 무시 (모든 사진에 min / max)"),
        ("⑥ 검색 없음(모든 사진) + 모델 판독 + 평균", "사진별 판독, 조건 무시 (모든 사진 평균)"),
        ("바닐라 (여러 장 한 번에)", "바닐라 (여러 장 한 번에)"),
        ("M1-Min 학생 (여러 장 한 번에)", "M1-Min 학생 (여러 장 한 번에)"),
        ("CE SFT (여러 장 한 번에)", "CE SFT (여러 장 한 번에)"),
        ("① 모델 검색 + 모델 판독 + 규칙 (= 사진별 분해)", "① 모델 검색 + 모델 판독 + 규칙 (사진별 분해)"),
        ("② 정답 검색 + 모델 판독 + 규칙", "② 정답 검색 + 모델 판독 + 규칙"),
        ("③ 정답 검색 + 모델 판독 + 평균", "③ 정답 검색 + 모델 판독 + 평균"),
        ("④ 모델 검색 + 정답 판독 + 규칙", "④ 모델 검색 + 정답 판독 + 규칙")]
fig, ax = plt.subplots(figsize=(9.5, 5.0))
ys = np.arange(len(ROWS))[::-1]
for (col, lab), yy in zip(ROWS, ys):
    for f, c, mk, dy in (("forall", BLUE, "o", 0.13), ("exists", ORANGE, "s", -0.13)):
        m = fam == f
        v = auc(O[col].to_numpy()[m], yes[m])
        ax.plot(v, yy + dy, mk, color=c, markersize=8, markeredgecolor="white", markeredgewidth=1.5,
                label={"forall": "∀ ALL", "exists": "∃ ANY"}[f] if yy == ys[0] else None)
        ax.text(v + 0.006, yy + dy, f"{v:.3f}", va="center", fontsize=7.5, color=INK)
ax.set_yticks(ys)
ax.set_yticklabels([lab for _, lab in ROWS], fontsize=8.5)
ax.axhline(ys[4] - 0.5, color="#dddddd", linewidth=1)
ax.set_xlim(0.45, 1.06)
ax.set_xlabel("AUC (N=5·10·20 합침)")
ax.grid(axis="x", color="#eeeeee", linewidth=0.8)
ax.set_axisbelow(True)
ax.legend(loc="upper left", fontsize=8.5, frameon=False)
ax.set_title("Visual Haystacks 분해: 검색·판독·집계 중 무엇을 정답으로 바꾸면 얼마나 오르나\n"
             "검색 = 기준 물체가 있는 사진 찾기, 판독 = 사진 한 장의 대상 유무 (바닐라에게 한 장씩 물음)\n"
             "정답 검색·정답 판독 = COCO 주석 사용", fontsize=9)
fig.tight_layout()
fig.savefig(f"{FIG}/oracle_decomp.png", dpi=160)
plt.close(fig)
print("saved")
