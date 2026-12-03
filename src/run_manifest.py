"""세션 실행 기록 run.json 작성 (docs/next_gpu_session.md 5절). 서버에서 실행 직전에 만든다.

    python -m src.run_manifest --out results/session1204/run.json --session session1204 --pred_commit <예측 문서 커밋> \
        --questions data/polarity/polarity_s1_main.jsonl … --models qwen2.5-vl-7b … --adapters ckpt/…/epoch1 … \
        --configs configs/default.yaml configs/tok_k4.yaml … --seeds 1 2 3 [--commands /tmp/jobs_g0.txt …]

기록하는 것: 예측 문서 커밋 해시, 실행 코드 커밋 해시(커밋되지 않은 변경 포함 여부), 문항 파일 해시, 모델 snapshot 과
학생 체크포인트 해시, 라이브러리 버전, GPU 환경, seed, 추론 설정, 작업 목록.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from importlib import metadata
from pathlib import Path

KST = timezone(timedelta(hours=9))
LIBS = ("torch", "torchvision", "transformers", "peft", "accelerate", "numpy", "pandas", "scipy", "pillow", "tokenizers")
CODE_DIRS = ("src", "scripts", "tests", "configs", "logs/queue_gen.sh")


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


def prediction_commit(rev: str) -> dict:
    full = git("rev-parse", "--verify", f"{rev}^{{commit}}")
    files = git("show", "--name-only", "--format=", full).splitlines()
    return dict(hash=full, committed=git("show", "-s", "--format=%cI", full), subject=git("show", "-s", "--format=%s", full),
                n_files=len(files), has_index="docs/PREREGISTRATION.md" in files,
                is_ancestor_of_code=subprocess.run(["git", "merge-base", "--is-ancestor", full, "HEAD"]).returncode == 0)


def code_commit() -> dict:
    lines = git("status", "--porcelain", "--untracked-files=all", "--", *CODE_DIRS).splitlines()
    modified = sorted(x[3:] for x in lines if not x.startswith("??"))
    untracked = sorted(x[3:] for x in lines if x.startswith("??") and "__pycache__" not in x)
    return dict(hash=git("rev-parse", "HEAD"), branch=git("rev-parse", "--abbrev-ref", "HEAD"),
                committed=git("show", "-s", "--format=%cI", "HEAD"), clean=not modified and not untracked,
                modified=modified, untracked=untracked)


def question_file(path: str) -> dict:
    with open(path, "rb") as f:
        n = sum(1 for _ in f)
    return dict(path=path, sha256=sha256(path), n=n)


def hf_snapshot(hf_id: str) -> dict:
    home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    root = home / "hub" / ("models--" + hf_id.replace("/", "--"))
    snaps = sorted(p.name for p in (root / "snapshots").glob("*")) if (root / "snapshots").exists() else []
    ref = (root / "refs" / "main").read_text().strip() if (root / "refs" / "main").exists() else None
    return dict(hf_id=hf_id, snapshots=snaps, ref_main=ref)


def model_entry(name: str) -> dict:
    from .models import MODEL_REGISTRY
    spec = MODEL_REGISTRY[name]
    return dict(name=name, family=spec.family, **hf_snapshot(spec.hf_id))


def adapter_entry(path: str) -> dict:
    p = Path(path)
    w = p / "adapter_model.safetensors"
    out = dict(path=path, sha256=sha256(w) if w.exists() else None)
    tc = p.parent / "train_config.json"
    if tc.exists():
        c = json.loads(tc.read_text())
        out["train_config"] = {k: c[k] for k in ("model", "loss", "teacher_rule", "seed", "lr", "rank", "steps") if k in c}
    return out


def libraries() -> dict:
    out = {"python": platform.python_version(), "platform": platform.platform()}
    for lib in LIBS:
        try:
            out[lib] = metadata.version(lib)
        except metadata.PackageNotFoundError:
            out[lib] = None
    return out


def gpu() -> dict:
    out = dict(devices=[], cuda=None)
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=20)
        out["devices"] = [x.strip() for x in r.stdout.splitlines() if x.strip()]
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    try:
        import torch
        out["cuda"] = torch.version.cuda
    except Exception:
        pass
    out["count"] = len(out["devices"])
    return out


def inference(configs: list[str]) -> dict:
    from .cot_eval import FINAL, Z_MAX_NEW
    from .data import load_config
    from .models_ext import SPECS
    cfgs = {}
    for c in configs:
        m = load_config(c)["model"]
        cfgs[c] = dict(sha256=sha256(c), max_pixels=m.get("max_pixels"), min_pixels=m.get("min_pixels"),
                       dtype=m.get("dtype"), attn_impl=m.get("attn_impl"))
    return dict(
        precision="본체는 설정의 dtype(bfloat16), 마지막 위치의 lm_head 만 float32",
        score="m = logit(Yes) − logit(No), 첫 답 토큰 자리. forward 1회, 생성 없음 (단계별 추론의 생성 조건 제외)",
        answer_tokens={"qwen 계열 (기존 5개 모델)": "공백 없는 변형 'Yes'/'No' (id 9454/2753)",
                       **{f: ("공백 변형 ' Yes'/' No'" if s["space"] else "공백 없는 변형 'Yes'/'No'") for f, s in SPECS.items()},
                       "단계별 추론의 Final answer 자리": "공백 변형 ' Yes'/' No'"},
        image={f: s["call_kw"] for f, s in SPECS.items()}, configs=cfgs,
        generation=dict(decoding="greedy (do_sample=False)", final_marker=FINAL, max_new_tokens={"Z": Z_MAX_NEW, "S·SR·SL": "8N + 24"}),
    )


def build(a) -> dict:
    now = datetime.now(KST)
    return dict(
        session=a.session, created_kst=now.strftime("%Y-%m-%d %H:%M:%S"), created_utc=now.astimezone(timezone.utc).isoformat(timespec="seconds"),
        doc="docs/next_gpu_session.md",
        prediction_commit=prediction_commit(a.pred_commit), code_commit=code_commit(),
        question_files=[question_file(p) for p in a.questions],
        models=[model_entry(m) for m in a.models], adapters=[adapter_entry(p) for p in a.adapters],
        libraries=libraries(), pip_freeze=a.pip_freeze, gpu=gpu(),
        seeds=dict(data=a.seeds, rules={"극성 2×2의 새 짝": "random.Random('polarity|<exists_yes qid>')",
                                        "반사실 주입에서 뒤집는 줄": "random.Random('cot|<qid>')", "분석 재추출": "numpy default_rng(0)"}),
        inference=inference(a.configs),
        commands={p: Path(p).read_text().splitlines() for p in a.commands},
        note=a.note,
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--session", required=True)
    ap.add_argument("--pred_commit", required=True, help="사전 예측 문서를 커밋한 해시 (docs/PREREGISTRATION.md 3절)")
    ap.add_argument("--questions", nargs="*", default=[])
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--adapters", nargs="*", default=[])
    ap.add_argument("--configs", nargs="*", default=["configs/default.yaml"])
    ap.add_argument("--seeds", type=int, nargs="*", default=[1, 2, 3])
    ap.add_argument("--commands", nargs="*", default=[], help="GPU별 작업 목록 파일")
    ap.add_argument("--pip_freeze", default=None, help="pip freeze 를 저장한 파일 경로")
    ap.add_argument("--note", default="")
    ap.add_argument("--allow_dirty", action="store_true", help="커밋되지 않은 코드가 있어도 기록한다 (점검용)")
    a = ap.parse_args(argv)
    man = build(a)
    cc = man["code_commit"]
    if not cc["clean"] and not a.allow_dirty:
        print("커밋되지 않은 코드가 있다 -> 먼저 커밋할 것:", *cc["modified"], *cc["untracked"], sep="\n  ")
        sys.exit(1)
    if not man["prediction_commit"]["is_ancestor_of_code"]:
        print("경고: 예측 문서 커밋이 실행 코드 커밋의 조상이 아니다")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(man, ensure_ascii=False, indent=1))
    print(f"wrote {a.out}: 예측 커밋 {man['prediction_commit']['hash'][:8]}, 코드 커밋 {cc['hash'][:8]} (clean={cc['clean']}), "
          f"문항 파일 {len(man['question_files'])}개, 모델 {len(man['models'])}개, 체크포인트 {len(man['adapters'])}개, GPU {man['gpu']['count']}장")


if __name__ == "__main__":
    main()
