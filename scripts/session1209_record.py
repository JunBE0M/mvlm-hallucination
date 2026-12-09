"""2026-12-09 GPU 세션 실행 기록 (docs/gpu_session_1207.md 3절). 레포 루트에서: python scripts/session1209_record.py
출력: results/session1209/{run.json, pip_freeze.txt}
"""
import csv
import glob
import hashlib
import json
import os
import subprocess
from datetime import datetime, timedelta, timezone

sh = lambda *c: subprocess.run(c, capture_output=True, text=True).stdout.strip()  # noqa: E731


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def last(path):
    return sh("git", "log", "-1", "--format=%h", "--", path)


FILES = sorted(set(sum([glob.glob(g, recursive=True) for g in (
    "results/large_model/**/*.*", "results/pope/raw/*.csv", "results/pope/analysis/*", "results/sofa/raw/*.csv", "results/sofa/analysis/*",
    "results/coco2017_custom/raw/retrain/*.csv", "results/coco2017_custom/raw/vanilla/*qwen32b*", "results/coco2017_custom/raw/m1/*qwen32b*",
    "results/polarity/raw/*qwen32b*", "results/coco2017_custom/analysis/retrain_check.*", "results/coco2017_custom/compute/runs_session1209.csv",
    "logs/run/rep/rep_compare.txt")], [])))
HF = os.environ.get("HF_HOME", "/workspace/.hf_home") + "/hub"
MODELS = {r: (os.listdir(f"{HF}/models--{r.replace('/', '--')}/snapshots") or [None])[0]
          for r in ("Qwen/Qwen2.5-VL-7B-Instruct", "Qwen/Qwen2.5-VL-3B-Instruct", "OpenGVLab/InternVL3-8B-hf", "Qwen/Qwen2.5-VL-32B-Instruct")}
os.makedirs("results/session1209", exist_ok=True)
freeze = sh("/venv/main/bin/python", "-m", "pip", "freeze") or sh("uv", "pip", "freeze", "--python", "/venv/main/bin/python")
open("results/session1209/pip_freeze.txt", "w").write(freeze + "\n")
runs = list(csv.DictReader(open("results/coco2017_custom/compute/runs_session1209.csv")))
now = datetime.now(timezone.utc)
rec = dict(
    session="2026-12-09 (한국시간 12-09 20:34 – 12-10 03:50), Vast.ai RTX 4090 48GB × 4",
    created_utc=now.isoformat(timespec="seconds"), created_kst=(now + timedelta(hours=9)).strftime("%Y-%m-%d %H:%M"),
    docs=["docs/gpu_session_1207.md", "docs/large_model.md", "docs/general_ability.md", "docs/sofa_baseline.md"],
    prediction_commits={"large_model.md": "ab536dc", "general_ability.md": "b3977e0 (시각 정정 da5f54e)", "sofa_baseline.md": "9e0bcc0 (시각 정정 da5f54e)"},
    code_commits={k: last(k) for k in ("scripts/retrain_check.py", "scripts/large_model_analysis.py", "scripts/pope_analysis.py",
                                       "scripts/sofa_analysis.py", "src/sofa.py", "scripts/make_pope.py", "scripts/check_large_model.py")},
    head=sh("git", "rev-parse", "--short", "HEAD"), worktree_clean_tracked=sh("git", "status", "--porcelain", "--untracked-files=no") == "",
    models=MODELS, gpu=sh("nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader").splitlines(),
    torch=sh("/venv/main/bin/python", "-c", "import torch,transformers;print(torch.__version__, torch.version.cuda, transformers.__version__)"),
    pip_freeze="results/session1209/pip_freeze.txt",
    runs=dict(n=len(runs), nonzero_exit=sum(r["exit_code"] != "0" for r in runs),
              gpu_hours=round(sum(float(r["elapsed_s"]) for r in runs) / 3600, 2), log="results/coco2017_custom/compute/runs_session1209.csv"),
    adapters={p: sha(p) for p in sorted(glob.glob("ckpt/*/epoch1/adapter_model.safetensors"))},
    files={p: sha(p) for p in FILES},
    note=("재학습 13개 중 12개 재현 (single_cnt ∀ AUC +.0098, '재학습한 학생'). SoFA σ=0 경로는 기존 바닐라와 최대 |Δm| .32/.44 (sofa_baseline.md 9-2). "
          "32B 의 GPU 시간은 2장 묶음이라 runs 의 elapsed 에 장 수를 곱하지 않았다. 체크포인트는 git 에 넣지 않는다."),
)
json.dump(rec, open("results/session1209/run.json", "w"), ensure_ascii=False, indent=1)
print(len(rec["files"]), "files,", len(rec["adapters"]), "adapters,", rec["runs"], rec["models"])
