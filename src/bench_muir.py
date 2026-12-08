"""MuirBench 일반 다중 이미지 능력 점검 (docs/general_bench.md, 사전 예측 P135–P137).

    python -m src.bench_muir convert [--revision <sha>] [--parquet_dir <dir>]
        # HF parquet -> bench/muirbench/images/, data/muirbench/muirbench.jsonl, data/muirbench/manifest.json
    python -m src.bench_muir run --model qwen2.5-vl-7b [--adapter ckpt/<name>/epoch1] --tag qwen7b_m2min \
        [--max_pixels 200704] [--min_pixels N] [--limit K]
        # -> results/muirbench/raw/<tag>.csv (+ .meta.json). 같은 --tag 로 다시 실행하면 이어서 한다
    python -m src.bench_muir adapter-check --model qwen2.5-vl-7b [--adapter ...] --ref <기존 COCO 결과 csv> [--list_images]
        # COCO test 문항 10개의 m 을 기존 결과와 비교 (차이 0.05 이내). --list_images 는 필요한 사진 경로만 출력
    python -m src.bench_muir report
        # results/muirbench/raw -> results/muirbench/analysis (지표, 짝 단위 재추출, P135–P137 판정)

프로토콜 (lmms-eval tasks/muirbench, 커밋 757f01500c77fd9043611bcea6ad8b012579426b 를 그대로 옮김)
  - 텍스트: "{question}\\nA. {o1}\\nB. {o2}...\\nAnswer with the option's letter from the given choices directly."
  - 텍스트를 "<image>" 로 나누고 조각 사이에 이미지를 순서대로 넣는다 (빈 조각은 넣지 않음).
    자리 수와 이미지 수가 다르면 이미지를 먼저 두고 텍스트를 뒤에 둔다 (MuirBench 2,600문항에는 해당 없음).
  - 생성: greedy (do_sample=False, temperature=None, top_p=None, num_beams=1), max_new_tokens=16,
    eos = tokenizer eos. 그 밖의 생성 설정은 모델 generation_config 기본값 그대로 (lmms-eval 도 덮어쓰지 않음).
  - 추출: 응답이 ^\\s*([A-Z])\\. 에 맞으면 그 글자, 아니면 응답 그대로. 채점: 소문자·앞뒤 공백 제거 후 정답 글자와 같음.
  - 유효 답: 추출값(앞뒤 공백 제거)이 그 문항의 보기 글자 가운데 하나 (대소문자 무시).
  - 보조: 첫 토큰 logit (생성의 prefill 마지막 위치 은닉 상태 -> fp32 lm_head). 따로 forward 하지 않는다.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import sys
import time
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path

HF_ID = "MUIRBENCH/MUIRBENCH"
LMMS_EVAL_REF = ("EvolvingLMMs-Lab/lmms-eval@757f01500c77fd9043611bcea6ad8b012579426b "
                 "lmms_eval/tasks/muirbench/{utils.py,muirbench.yaml}")
BENCH_DIR = "bench/muirbench"
DATA_DIR = "data/muirbench"
QFILE = f"{DATA_DIR}/muirbench.jsonl"
RAW = "results/muirbench/raw"
ANA = "results/muirbench/analysis"
POST_PROMPT = "\nAnswer with the option's letter from the given choices directly."
NONE_OPTION = "None of the choices provided"
LETTERS = "ABCDEFGHIJ"
MAX_NEW_TOKENS = 16
KST = timezone(timedelta(hours=9))

# 실행 태그 -> (백본, 조건). docs/general_bench.md 2절. hires 는 7절 파이프라인 점검 (판정에 쓰지 않음)
TAGS = {
    "qwen3b_vanilla": ("qwen3b", "Vanilla"), "qwen3b_m2mean": ("qwen3b", "M2-Mean"), "qwen3b_m2min": ("qwen3b", "M2-Min"),
    "qwen7b_vanilla": ("qwen7b", "Vanilla"), "qwen7b_ce": ("qwen7b", "CE SFT"),
    "qwen7b_m1mean": ("qwen7b", "M1-Mean"), "qwen7b_m1min": ("qwen7b", "M1-Min"),
    "qwen7b_m2mean": ("qwen7b", "M2-Mean"), "qwen7b_m2min": ("qwen7b", "M2-Min"),
    "internvl8b_vanilla": ("internvl8b", "Vanilla"), "internvl8b_m2mean": ("internvl8b", "M2-Mean"),
    "internvl8b_m2min": ("internvl8b", "M2-Min"),
}
HIRES_TAG = "qwen7b_vanilla_hires"
PUBLISHED_7B = 59.6        # Qwen2.5-VL 기술 보고서 arXiv 2502.13923v1 Table 3
HIRES_TOL = 4.0            # %p, 오류 찾기용 (판정 아님)
# 사전 예측 (docs/general_bench.md 6절). (백본, Min 조건, Mean 조건)
PAIRS = [("qwen7b", "M1-Min", "M1-Mean"), ("qwen7b", "M2-Min", "M2-Mean"),
         ("qwen3b", "M2-Min", "M2-Mean"), ("internvl8b", "M2-Min", "M2-Mean")]
P135_MIN, P136_MIN, P137_MIN = -2.0, -3.0, -5.0
N_BOOT = 2000

COLUMNS = ["qid", "idx", "task", "answerable", "counterpart_idx", "n_images", "n_options", "answer",
           "response", "extracted", "correct", "valid",
           *[f"logit_{c}" for c in LETTERS[:5]], "choice_pred", "choice_correct",
           "first_id", "first_token", "first_valid", "n_gen_tokens", "n_input_tokens",
           "model", "adapter", "max_pixels", "min_pixels", "sec"]


# ----------------------------------------------------------------------------- 프로토콜 (순수 함수)
def doc_to_text(question: str, options: list[str]) -> str:
    """lmms-eval muir_doc_to_text (pre_prompt "", post_prompt POST_PROMPT)."""
    letters = [chr(ord("A") + i) for i in range(len(options))]
    choices = "\n".join(f"{o}. {c}" for o, c in zip(letters, options))
    return f"{question}\n{choices}{POST_PROMPT}"


def text_to_segments(text: str, n_images: int) -> tuple[list[dict], bool]:
    """lmms-eval muir_doc_to_messages 의 content 순서. 반환: (segments, fallback).
    segment = {"type": "text", "text": s} 또는 {"type": "image", "index": k}."""
    parts = text.split("<image>")
    if len(parts) - 1 != n_images:
        return [{"type": "image", "index": k} for k in range(n_images)] + [{"type": "text", "text": text}], True
    seg = []
    for i, p in enumerate(parts):
        if p:
            seg.append({"type": "text", "text": p})
        if i < n_images:
            seg.append({"type": "image", "index": i})
    return seg, False


_OPT_RE = re.compile(r"^\s*([A-Z])\.")


def extract(resp: str) -> str:
    """lmms-eval MultiChoiceRegexFilter.apply: 맨 앞 "X." 이면 X, 아니면 응답 그대로."""
    m = _OPT_RE.match(resp)
    return m.group(1) if m else resp


def is_correct(pred: str, answer: str) -> bool:
    """lmms-eval muir_aggregation."""
    return pred.lower().strip() == answer.lower().strip()


def is_valid(pred: str, letters: str) -> bool:
    p = pred.strip().upper()
    return len(p) == 1 and p in letters


def is_none_option(s: str) -> bool:
    return s.strip().startswith(NONE_OPTION)


# ----------------------------------------------------------------------------- convert
def _sha(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _now() -> str:
    return datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S KST")


def _image_ext(data: bytes) -> str:
    from PIL import Image
    with Image.open(io.BytesIO(data)) as im:
        fmt = (im.format or "PNG").lower()
    return {"jpeg": "jpg"}.get(fmt, fmt)


def build_records(df, image_dir: str | Path, rel_to: str | Path) -> list[dict]:
    """parquet DataFrame -> 문항 레코드. 이미지는 원본 바이트 그대로 image_dir 에 저장."""
    image_dir, rel_to = Path(image_dir), Path(rel_to)
    image_dir.mkdir(parents=True, exist_ok=True)
    recs = []
    for row in df.itertuples(index=False):
        options = [str(o) for o in row.options]
        letters = LETTERS[:len(options)]
        if row.answer not in letters:
            raise ValueError(f"idx {row.idx}: answer {row.answer!r} not in {letters}")
        paths = []
        for k, im in enumerate(row.image_list):
            data = im["bytes"] if isinstance(im, dict) else im
            p = image_dir / f"{row.idx}_{k}.{_image_ext(data)}"
            if not p.exists() or p.stat().st_size != len(data):
                p.write_bytes(data)
            paths.append(str(p.relative_to(rel_to)))
        text = doc_to_text(row.question, options)
        seg, fallback = text_to_segments(text, len(paths))
        recs.append(dict(
            qid=str(row.idx), idx=int(row.idx), task=row.task, image_relation=row.image_relation,
            image_type=row.image_type, question=row.question, options=options, answer=row.answer,
            letters=letters, counterpart_idx=int(row.counterpart_idx),
            answerable=not is_none_option(options[letters.index(row.answer)]),
            text=text, segments=seg, fallback=fallback, image_paths=paths, n_images=len(paths)))
    return recs


def check_records(recs: list[dict]) -> list[str]:
    """설계 문서 3절의 사실을 다시 확인. 문제 목록을 돌려준다 (빈 목록이면 통과)."""
    probs = []
    by = {r["idx"]: r for r in recs}
    if len(by) != len(recs):
        probs.append("duplicate idx")
    for r in recs:
        c = by.get(r["counterpart_idx"])
        if c is None or c["counterpart_idx"] != r["idx"]:
            probs.append(f"idx {r['idx']}: counterpart not symmetric")
        elif c["task"] != r["task"]:
            probs.append(f"idx {r['idx']}: counterpart in another task")
        elif c["answerable"] == r["answerable"]:
            probs.append(f"idx {r['idx']}: pair does not have exactly one unanswerable item")
        if r["fallback"]:
            probs.append(f"idx {r['idx']}: <image> markers != images (visuals-first fallback)")
    return probs


def convert(revision: str | None = None, parquet_dir: str | None = None, bench_dir: str = BENCH_DIR,
            data_dir: str = DATA_DIR) -> dict:
    import pandas as pd
    if parquet_dir is None:
        from huggingface_hub import HfApi, snapshot_download
        info = HfApi().dataset_info(HF_ID, revision=revision)
        revision = info.sha
        parquet_dir = snapshot_download(HF_ID, repo_type="dataset", revision=revision,
                                        allow_patterns=["*.parquet", "README.md"])
    files = sorted(Path(parquet_dir).rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet under {parquet_dir}")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    recs = build_records(df, Path(bench_dir) / "images", bench_dir)
    probs = check_records(recs)
    Path(data_dir).mkdir(parents=True, exist_ok=True)
    qpath = Path(data_dir) / "muirbench.jsonl"
    with open(qpath, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    man = dict(
        created=_now(), hf_id=HF_ID, revision=revision, lmms_eval_ref=LMMS_EVAL_REF,
        parquet={str(p.name): _sha(p) for p in files}, questions=str(qpath), questions_sha256=_sha(qpath),
        n_items=len(recs), n_images=sum(r["n_images"] for r in recs),
        n_answerable=sum(r["answerable"] for r in recs), n_fallback=sum(r["fallback"] for r in recs),
        n_options={k: sum(len(r["options"]) == k for r in recs) for k in range(2, 11) if any(len(r["options"]) == k for r in recs)},
        problems=probs[:50], n_problems=len(probs))
    (Path(data_dir) / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in man.items() if k != "problems"}, ensure_ascii=False, indent=1))
    if probs:
        print(f"[warn] {len(probs)} problem(s), first: {probs[:5]}")
    return man


# ----------------------------------------------------------------------------- 모델 입력과 생성
def build_inputs(vlm, rec: dict, images: list):
    """segments 순서대로 text·image 를 넣은 사용자 차례 하나 -> processor 입력."""
    content = [{"type": "image"} if s["type"] == "image" else {"type": "text", "text": s["text"]}
               for s in rec["segments"]]
    order = [s["index"] for s in rec["segments"] if s["type"] == "image"]
    imgs = [images[k] for k in order]
    text = vlm.processor.apply_chat_template([{"role": "user", "content": content}],
                                             tokenize=False, add_generation_prompt=True)
    kw = getattr(vlm, "_call_kw", None)
    if kw is None:                                   # QwenVL25: 해상도는 호출 시 size 로
        kw = {"size": vlm.size}
    if getattr(vlm, "family", None) == "llava_onevision":
        imgs = [imgs]
    inputs = vlm.processor(text=[text], images=imgs, return_tensors="pt", **kw)
    return inputs.to(vlm.model.device)


def letter_ids(tokenizer) -> dict[str, int]:
    from .models import _single_token_id
    return {c: _single_token_id(tokenizer, c) for c in LETTERS[:5]}


def generate_one(vlm, inputs, max_new_tokens: int = MAX_NEW_TOKENS) -> tuple[str, "object", int]:
    """greedy 생성 1회. 반환: (응답 문자열, 첫 토큰 fp32 logits [V] (cpu), 생성 토큰 수).
    첫 토큰 logits 는 prefill 의 마지막 위치 은닉 상태를 forward hook 으로 받아 fp32 lm_head 로 계산한다
    (forward_last_logits 와 같은 경로, forward 를 따로 하지 않음)."""
    torch = vlm._torch
    tok = vlm.processor.tokenizer
    cap = {}

    def hook(_mod, _args, out):
        if "h" not in cap:
            hs = getattr(out, "last_hidden_state", None)
            if hs is None:
                hs = out[0]
            cap["h"] = hs[0, -1].detach()

    handle = vlm.model.model.register_forward_hook(hook)
    try:
        with torch.inference_mode():
            out = vlm.model.generate(
                **inputs, do_sample=False, temperature=None, top_p=None, num_beams=1,
                max_new_tokens=max_new_tokens, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id,
                use_cache=True)
    finally:
        handle.remove()
    if getattr(vlm, "_lm_head_fp32", None) is None:
        vlm._lm_head_fp32 = vlm.model.lm_head.weight.detach().float()
    with torch.inference_mode():
        logits = torch.nn.functional.linear(cap["h"].float(), vlm._lm_head_fp32).cpu()
    new = out[0, inputs["input_ids"].shape[1]:]
    resp = vlm.processor.batch_decode([new], skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
    return resp, logits, int(new.shape[0])


def score_row(rec: dict, resp: str, logits, n_gen: int, lids: dict[str, int], tokenizer) -> dict:
    letters = rec["letters"]
    ext = extract(resp)
    row = {k: rec.get(k) for k in ("qid", "idx", "task", "answerable", "counterpart_idx", "n_images", "answer")}
    row.update(n_options=len(letters), response=resp, extracted=ext,
               correct=int(is_correct(ext, rec["answer"])), valid=int(is_valid(ext, letters)))
    lv = {c: float(logits[lids[c]]) for c in letters}
    for c in LETTERS[:5]:
        row[f"logit_{c}"] = lv.get(c)
    choice = max(letters, key=lambda c: lv[c])
    first = int(logits.argmax())
    row.update(choice_pred=choice, choice_correct=int(choice == rec["answer"]),
               first_id=first, first_token=tokenizer.decode([first]),
               first_valid=int(first in {lids[c] for c in letters}), n_gen_tokens=n_gen)
    return row


def load_bench_images(rec: dict, bench_dir: str = BENCH_DIR) -> list:
    from PIL import Image
    out = []
    for p in rec["image_paths"]:
        with Image.open(Path(bench_dir) / p) as im:
            out.append(im.convert("RGB"))           # lmms-eval muir_doc_to_visual 과 같음
    return out


# ----------------------------------------------------------------------------- run
def _gen_config(vlm) -> dict:
    gc = vlm.model.generation_config
    keys = ("do_sample", "temperature", "top_p", "top_k", "repetition_penalty", "num_beams",
            "eos_token_id", "pad_token_id", "bos_token_id")
    return {k: getattr(gc, k, None) for k in keys}


def run(args) -> None:
    from .io_utils import ResumableCsvWriter
    from .models import load_model

    recs = [json.loads(l) for l in open(args.questions, encoding="utf-8")]
    if args.limit:
        recs = recs[:args.limit]
    out = Path(args.out_dir) / f"{args.tag}.csv"
    with ResumableCsvWriter(out, COLUMNS, flush_every=args.flush_every) as w:
        todo = [r for r in recs if r["qid"] not in w.done]
        print(f"{len(recs)} items, {len(recs) - len(todo)} done, {len(todo)} to run -> {out}", flush=True)
        if not todo:
            return
        vlm = load_model(args.model, attn_impl=args.attn_impl, dtype=args.dtype, max_pixels=args.max_pixels,
                         min_pixels=args.min_pixels, device=args.device, adapter=args.adapter)
        tok = vlm.processor.tokenizer
        lids = letter_ids(tok)
        n_lora = sum(1 for n, _ in vlm.model.named_modules() if n.endswith("lora_A"))
        meta = dict(started=_now(), tag=args.tag, model=args.model, vlm_name=vlm.name, adapter=args.adapter,
                    n_lora_modules=n_lora, size=getattr(vlm, "size", None), call_kw=getattr(vlm, "_call_kw", None),
                    letter_ids=lids, generation_config=_gen_config(vlm), max_new_tokens=args.max_new_tokens,
                    lmms_eval_ref=LMMS_EVAL_REF, questions=args.questions, questions_sha256=_sha(args.questions),
                    argv=sys.argv)
        Path(str(out) + ".meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1, default=str))
        print(json.dumps(meta, ensure_ascii=False, default=str), flush=True)
        torch = vlm._torch
        oom_log = Path(str(out) + ".oom.txt")
        t0, n_err = time.time(), 0
        for i, rec in enumerate(todo, 1):
            t1 = time.time()
            try:
                images = load_bench_images(rec, args.bench_dir)
                inputs = build_inputs(vlm, rec, images)
                resp, logits, n_gen = generate_one(vlm, inputs, args.max_new_tokens)
                row = score_row(rec, resp, logits, n_gen, lids, tok)
                row.update(n_input_tokens=int(inputs["input_ids"].shape[1]), model=vlm.name, adapter=args.adapter or "",
                           max_pixels=args.max_pixels, min_pixels=args.min_pixels, sec=round(time.time() - t1, 3))
                w.write(row)
            except torch.cuda.OutOfMemoryError:
                # 설계 7절: 빼지 않는다. 기록만 하고 넘어가며, 같은 --tag 로 더 큰 GPU 에서 다시 실행하면 이 문항만 돈다
                with open(oom_log, "a") as f:
                    f.write(f"{rec['qid']}\t{_now()}\n")
                print(f"[oom] {rec['qid']}", flush=True)
                torch.cuda.empty_cache()
            except Exception:
                n_err += 1
                print(f"[error] {rec['qid']}\n{traceback.format_exc()}", flush=True)
                if n_err > 5:
                    raise RuntimeError("too many errors, aborting")
            if i % 100 == 0 or i == len(todo):
                el = time.time() - t0
                print(f"{i}/{len(todo)}  {el / i:.2f}s/item  errors={n_err}", flush=True)


# ----------------------------------------------------------------------------- adapter-check
def adapter_check(args) -> int:
    """설계 7절: COCO test 문항 n개의 m 을 기존 결과 csv 와 비교. 문항은 questions 파일 순서의 앞에서 n개."""
    import pandas as pd
    from .data import read_jsonl
    ref = pd.read_csv(args.ref)
    have = set(ref["qid"])
    qs = [q for q in read_jsonl(args.questions) if q["qid"] in have][:args.n]
    if args.list_images:
        for p in sorted({p for q in qs for p in q["image_paths"]}):
            print(p)
        return 0
    from .models import load_images, load_model
    max_pixels = int(ref["max_pixels"].iloc[0])
    vlm = load_model(args.model, attn_impl=args.attn_impl, dtype=args.dtype, max_pixels=max_pixels,
                     device=args.device, adapter=args.adapter)
    n_lora = sum(1 for n, _ in vlm.model.named_modules() if n.endswith("lora_A"))
    refm = ref.set_index("qid")["m"]
    rows = []
    for q in qs:
        inputs = vlm.build_inputs(load_images(q["image_paths"], args.coco_root), q["question"])
        ly, ln = vlm.get_yes_no_logits(inputs)
        rows.append(dict(qid=q["qid"], m=ly - ln, ref_m=float(refm[q["qid"]]), diff=abs(ly - ln - float(refm[q["qid"]]))))
    worst = max(r["diff"] for r in rows)
    res = dict(time=_now(), model=args.model, adapter=args.adapter, ref=args.ref, n_lora_modules=n_lora,
               max_pixels=max_pixels, n=len(rows), max_abs_diff=worst, tol=args.tol, ok=worst <= args.tol, rows=rows)
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    name = Path(args.adapter).parent.name if args.adapter else f"{args.model}_vanilla"
    Path(args.out_dir, f"adapter_check_{name}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(f"[adapter-check] {name}: lora={n_lora} max|Δm|={worst:.4f} tol={args.tol} -> {'OK' if res['ok'] else 'FAIL'}")
    return 0 if res["ok"] else 1


# ----------------------------------------------------------------------------- report
def pair_keys(df) -> "object":
    """답할 수 있는/없는 짝 키 (작은 idx, 큰 idx)."""
    import numpy as np
    a, b = df["idx"].to_numpy(), df["counterpart_idx"].to_numpy()
    return np.where(a < b, a * 100000 + b, b * 100000 + a)


def pair_resamples(pair_task: dict, n_boot: int, seed: int = 0):
    """과제 안에서 짝을 복원 추출. pair_task: {짝 키: 과제}. 반환: (짝 키 배열, [n_boot, n_pair] 위치 행렬)."""
    import numpy as np
    rng = np.random.default_rng(seed)
    keys = np.array(sorted(pair_task))
    tasks = np.array([pair_task[k] for k in keys])
    cols = []
    for t in sorted(set(tasks)):
        pos = np.flatnonzero(tasks == t)
        cols.append(pos[rng.integers(0, len(pos), size=(n_boot, len(pos)))])
    return keys, np.concatenate(cols, axis=1)


def pair_scores(df, keys, col: str):
    """짝마다 col 의 합 (문항 2개). keys 순서."""
    import pandas as pd
    s = pd.Series(df[col].to_numpy(dtype=float), index=pair_keys(df)).groupby(level=0).sum()
    return s.reindex(keys).to_numpy()


def load_raw(raw_dir: str = RAW, n_items: int = 2600) -> tuple[dict, dict]:
    """반환: (태그 -> DataFrame, 태그 -> 상태 문자열). 문항 수가 모자라거나 메모리 초과 기록이 남은 조건은 불완전."""
    import pandas as pd
    frames, status = {}, {}
    for tag in list(TAGS) + [HIRES_TAG]:
        p = Path(raw_dir) / f"{tag}.csv"
        if not p.exists():
            status[tag] = "missing"
            continue
        df = pd.read_csv(p, keep_default_na=False, na_values=[""])
        df = df.drop_duplicates("qid", keep="last")
        oom = Path(str(p) + ".oom.txt")
        oom_q = {l.split("\t")[0] for l in oom.read_text().splitlines()} if oom.exists() else set()
        oom_left = oom_q - set(df["qid"].astype(str))
        frames[tag] = df
        if len(df) != n_items or oom_left:
            status[tag] = f"incomplete ({len(df)}/{n_items}, unresolved OOM {len(oom_left)})"
        else:
            status[tag] = "complete"
    return frames, status


def summarize(df) -> dict:
    out = dict(n=len(df), gen_acc=100 * df["correct"].mean(), valid=100 * df["valid"].mean(),
               choice_acc=100 * df["choice_correct"].mean(), first_valid=100 * df["first_valid"].mean())
    for flag, name in ((True, "answerable"), (False, "unanswerable")):
        sub = df[df["answerable"].astype(str).str.lower().isin(["true", "1"]) == flag]
        out[f"gen_acc_{name}"] = 100 * sub["correct"].mean() if len(sub) else float("nan")
    return out


def compare(frames: dict, a: str, b: str, col: str, keys, idx, n_items: int) -> dict:
    """태그 a − 태그 b 의 col 비율 차이 (%p), 짝 단위 재추출 구간."""
    import numpy as np
    sa, sb = pair_scores(frames[a], keys, col), pair_scores(frames[b], keys, col)
    point = 100 * (sa.sum() - sb.sum()) / n_items
    boots = 100 * (sa[idx].sum(1) - sb[idx].sum(1)) / n_items
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return dict(a=a, b=b, metric=col, diff=point, lo=lo, hi=hi)


def tag_of(backbone: str, cond: str) -> str:
    return next(t for t, v in TAGS.items() if v == (backbone, cond))


def judge(frames: dict, status: dict, n_boot: int = N_BOOT, seed: int = 0) -> tuple[list[dict], list[dict]]:
    """P135–P137 판정과 기술 비교. 반환: (판정 행, 비교 행)."""
    import pandas as pd
    ok = {t for t, s in status.items() if s == "complete" and t in frames}
    comps, verdicts = [], []
    if ok:
        base = frames[sorted(ok)[0]]                   # 완전한 조건 하나를 기준으로 짝·과제를 정한다
        n_items = len(base)
        pt = pd.Series(base["task"].to_numpy(), index=pair_keys(base)).groupby(level=0).first().to_dict()
        keys, idx = pair_resamples(pt, n_boot, seed)

    def cmp(a, b, col):
        if a in ok and b in ok:
            r = compare(frames, a, b, col, keys, idx, n_items)
            comps.append(r)
            return r
        return None

    for bb, mn, me in PAIRS:
        tmin, tmean, tvan = tag_of(bb, mn), tag_of(bb, me), tag_of(bb, "Vanilla")
        for pid, (a, b, col, thr) in {"P135": (tmin, tmean, "correct", P135_MIN),
                                      "P136": (tmin, tvan, "correct", P136_MIN),
                                      "P137": (tmin, tvan, "valid", P137_MIN)}.items():
            r = cmp(a, b, col)
            if r is None:
                verdicts.append(dict(pred=pid, a=a, b=b, metric=col, thr=thr, verdict="판정 불가 (조건 불완전)"))
            else:
                verdicts.append(dict(pred=pid, **r, thr=thr, verdict="맞음" if r["diff"] >= thr else "틀림",
                                     ci_above_thr=bool(r["lo"] >= thr)))
    for t, (bb, cond) in TAGS.items():                 # 예측 없는 기술 비교: 다른 학생 − Vanilla
        if cond in ("CE SFT", "M1-Mean", "M2-Mean"):
            for col in ("correct", "valid"):
                cmp(t, tag_of(bb, "Vanilla"), col)
    return verdicts, comps


def report(raw_dir: str = RAW, out_dir: str = ANA, n_boot: int = N_BOOT) -> str:
    import pandas as pd
    frames, status = load_raw(raw_dir)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    lines = [f"# MuirBench 일반 능력 점검 ({_now()})", "", "## 조건 상태"]
    lines += [f"- {t}: {s}" for t, s in status.items()]
    if not frames:
        txt = "\n".join(lines + ["", "결과 파일 없음"])
        Path(out_dir, "report.txt").write_text(txt)
        return txt
    summ = pd.DataFrame([dict(tag=t, backbone=TAGS.get(t, ("qwen7b", "Vanilla (hires)"))[0],
                              condition=TAGS.get(t, ("qwen7b", "Vanilla (hires)"))[1], status=status[t], **summarize(df))
                         for t, df in frames.items()])
    summ.to_csv(Path(out_dir, "summary.csv"), index=False)
    per_task = pd.concat([df.assign(tag=t).groupby(["tag", "task"])["correct"].mean().mul(100).rename("gen_acc")
                          .reset_index() for t, df in frames.items()])
    per_task.to_csv(Path(out_dir, "per_task.csv"), index=False)
    lines += ["", "## 조건별 지표 (%)", summ.round(2).to_string(index=False)]
    if HIRES_TAG in frames:
        acc = 100 * frames[HIRES_TAG]["correct"].mean()
        flag = "점검 필요" if abs(acc - PUBLISHED_7B) > HIRES_TOL else "범위 안"
        lines += ["", f"## 파이프라인 점검 (판정 아님): 7B 고해상도 {acc:.1f} vs 공개 {PUBLISHED_7B} "
                      f"(차이 {acc - PUBLISHED_7B:+.1f}%p, 기준 ±{HIRES_TOL}) -> {flag}"]
    verdicts, comps = judge(frames, status, n_boot)
    pd.DataFrame(comps).to_csv(Path(out_dir, "comparisons.csv"), index=False)
    pd.DataFrame(verdicts).to_csv(Path(out_dir, "predictions.csv"), index=False)
    lines += ["", f"## 사전 예측 (점추정으로 판정, 짝 단위 재추출 {n_boot}회 95% 구간)"]
    for v in verdicts:
        if "diff" in v:
            lines.append(f"- {v['pred']} {v['a']} − {v['b']} [{v['metric']}]: {v['diff']:+.2f} [{v['lo']:+.2f}, {v['hi']:+.2f}]"
                         f" 기준 ≥ {v['thr']} -> {v['verdict']} (구간 하한도 기준 이상: {v['ci_above_thr']})")
        else:
            lines.append(f"- {v['pred']} {v['a']} − {v['b']}: {v['verdict']}")
    lines += ["", "## 예측 없는 비교 (학생 − Vanilla)"]
    for c in comps:
        if c["b"].endswith("vanilla") and TAGS[c["a"]][1] in ("CE SFT", "M1-Mean", "M2-Mean"):
            lines.append(f"- {c['a']} − {c['b']} [{c['metric']}]: {c['diff']:+.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}]")
    txt = "\n".join(lines)
    Path(out_dir, "report.txt").write_text(txt)
    print(txt)
    return txt


# ----------------------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert")
    c.add_argument("--revision", default=None)
    c.add_argument("--parquet_dir", default=None, help="이미 받은 parquet 폴더 (없으면 HF 에서 받음)")
    c.add_argument("--bench_dir", default=BENCH_DIR)
    c.add_argument("--data_dir", default=DATA_DIR)

    def model_args(p):
        p.add_argument("--model", required=True)
        p.add_argument("--adapter", default=None)
        p.add_argument("--attn_impl", default="sdpa")
        p.add_argument("--dtype", default="bfloat16")
        p.add_argument("--device", default="cuda")

    r = sub.add_parser("run")
    model_args(r)
    r.add_argument("--tag", required=True)
    r.add_argument("--questions", default=QFILE)
    r.add_argument("--bench_dir", default=BENCH_DIR)
    r.add_argument("--out_dir", default=RAW)
    r.add_argument("--max_pixels", type=int, default=200704)
    r.add_argument("--min_pixels", type=int, default=None)
    r.add_argument("--max_new_tokens", type=int, default=MAX_NEW_TOKENS)
    r.add_argument("--limit", type=int, default=None)
    r.add_argument("--flush_every", type=int, default=20)

    a = sub.add_parser("adapter-check")
    model_args(a)
    a.add_argument("--ref", required=True, help="기존 COCO test 결과 csv (m, max_pixels 열)")
    a.add_argument("--questions", default="data/splits/coco2017_seed1/test.jsonl")
    a.add_argument("--coco_root", default=".")
    a.add_argument("--n", type=int, default=10)
    a.add_argument("--tol", type=float, default=0.05)
    a.add_argument("--out_dir", default=ANA)
    a.add_argument("--list_images", action="store_true")

    p = sub.add_parser("report")
    p.add_argument("--raw_dir", default=RAW)
    p.add_argument("--out_dir", default=ANA)
    p.add_argument("--n_boot", type=int, default=N_BOOT)

    args = ap.parse_args(argv)
    if args.cmd == "convert":
        convert(args.revision, args.parquet_dir, args.bench_dir, args.data_dir)
    elif args.cmd == "run":
        run(args)
    elif args.cmd == "adapter-check":
        sys.exit(adapter_check(args))
    elif args.cmd == "report":
        report(args.raw_dir, args.out_dir, args.n_boot)


if __name__ == "__main__":
    main()
