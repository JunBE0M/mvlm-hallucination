"""MIHBench 추가 분석 그림 (mih_extra.py 의 출력 사용). 레포 루트에서 실행. -> docs/figs/mihbench/"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402

S = os.environ.get("OUT", "results/mihbench/analysis/extra")
FIG = os.environ.get("FIG", "docs/figs/mihbench")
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
GRAY = "#9c9c9c"
TH = pd.read_csv(f"{S}/val_thresholds.csv", index_col=0)
R = pd.read_csv(f"{S}/metrics.csv")


def auc_of(sub, k):
    return R[(R.subset == sub) & (R.method == k) & (R.metric == "auc")].value.iloc[0]


# ---------------------------------------------------------------- 그림 1: 점수 분포 (single_cx)
D = pd.read_csv(f"{S}/scores_single_cx.csv", index_col=0)
yes = D.yes.astype(bool).to_numpy()
SHOW = ["바닐라", "m1-min", "단일 SFT (노출 일치)", "M2-Mean 학생", "M1-Mean 학생", "M2-Min 학생 (b)", "CE SFT", "GT 학생",
        "M1-Min 학생"]
fig, axes = plt.subplots(3, 3, figsize=(10.5, 8.2))
for ax, k in zip(axes.ravel(), SHOW):
    x = D[k].to_numpy(float)
    lo, hi = np.percentile(x, [0.5, 99.5])
    bins = np.linspace(lo, hi, 36)
    ax.hist(x[yes], bins=bins, histtype="step", linewidth=2, color=BLUE, label="정답 Yes (모두 있음)")
    ax.hist(x[~yes], bins=bins, histtype="step", linewidth=2, color=ORANGE, linestyle=(0, (4, 2)), label="정답 No (반례 한 장)")
    ax.axvline(0, color="#333333", linewidth=1)
    ax.axvline(TH.loc[k, "C"], color=GRAY, linewidth=1.2, linestyle=(0, (2, 2)))
    ax.set_title(f"{k}  (AUC {auc_of('single_cx', k):.3f})", fontsize=9.5)
    ax.set_xlabel("m = logit(Yes) - logit(No)")
    ax.grid(axis="y", color="#eeeeee", linewidth=0.8)
    ax.set_axisbelow(True)
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.925), ncol=2, fontsize=9, frameon=False)
fig.suptitle("MIHBench Existence single_cx (465문항, Qwen2.5-VL-7B): 정답별 점수 분포\n"
             "검은 실선 = 임계값 0, 회색 점선 = COCO val에서 고른 임계값 (규칙 C, N=3)", fontsize=10.5)
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.savefig(f"{FIG}/score_dist_single_cx.png", dpi=160)
plt.close(fig)

# ---------------------------------------------------------------- 그림 2: ROC (single_cx, label_consistent)
ROC = [("바닐라", BLUE, "-"), ("m1-min", ORANGE, "-"), ("M1-Mean 학생", AQUA, (0, (4, 2))),
       ("M2-Min 학생 (b)", YELLOW, (0, (1, 1.5))), ("CE SFT", MAGENTA, (0, (6, 2, 1, 2))), ("M1-Min 학생", GREEN, "-")]


def roc(x, y):
    t = np.sort(np.unique(x))[::-1]
    tpr = np.array([(x[y] >= v).mean() for v in t])
    fpr = np.array([(x[~y] >= v).mean() for v in t])
    return np.r_[0, fpr, 1], np.r_[0, tpr, 1]


fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.0))
for ax, sub, title in zip(axes, ("single_cx", "label_consistent"),
                          ("single_cx (465문항)", "label_consistent (1,766문항)")):
    Dd = pd.read_csv(f"{S}/scores_{sub}.csv", index_col=0)
    y = Dd.yes.astype(bool).to_numpy()
    ax.plot([0, 1], [0, 1], color="#dddddd", linewidth=1)
    for k, c, ls in ROC:
        x = Dd[k].to_numpy(float)
        f, t = roc(x, y)
        ax.plot(f, t, color=c, linestyle=ls, linewidth=2, label=f"{k} ({auc_of(sub, k):.3f})")
        p0 = x > 0
        ax.plot(p0[~y].mean(), p0[y].mean(), "o", color=c, markersize=8, markeredgecolor="white", markeredgewidth=2)
        pc = x > TH.loc[k, "C"]
        ax.plot(pc[~y].mean(), pc[y].mean(), "^", color=c, markersize=8, markeredgecolor="white", markeredgewidth=2)
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.set_xlabel("거짓 Yes 비율 (정답 No를 Yes로)")
    ax.set_ylabel("적중 (정답 Yes를 Yes로)")
    ax.set_title(title, fontsize=10)
    ax.grid(color="#eeeeee", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", fontsize=8, frameon=False, title="방법 (AUC)", title_fontsize=8)
fig.suptitle("MIHBench Existence ROC (Qwen2.5-VL-7B). ● 임계값 0, ▲ COCO val 임계값 (규칙 C)", fontsize=10.5)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(f"{FIG}/roc.png", dpi=160)
plt.close(fig)
print("saved")
