"""SoFA (SoFt Attention; Tian et al., CVPR 2025, arXiv 2503.13792) 기준선 (docs/sofa_baseline.md).

논문 4.2절 식 (2): H_soft = Softmax(QKᵀ/√d) ⊙ M_soft V,  M_soft = (1−σ)·1_causal + σ·1_bidirectional.
"이미지 사이(inter-image) attention 만 바꾸고 텍스트 사이의 causal attention 은 유지", "두 층마다 적용".
공식 코드는 공개되지 않았다 (github.com/xytian1008/sofa, 2025-06-12 커밋 16d8b8f: README "Coming soon" 뿐).

우리 구현 (해석, docs/sofa_baseline.md 2절):
  - 두 마스크로 각각 정규화된 attention 을 계산해 선형 보간한다: A = (1−σ)·softmax(S + mask_causal) + σ·softmax(S + mask_bidir).
    attention 출력은 가중치에 선형이므로 out = (1−σ)·out_causal + σ·out_bidir 로 계산한다 (행 합 1 유지).
  - mask_bidir: causal 마스크에서 "이미지 i 의 토큰(질의) → 이미지 j>i 의 토큰(키)" 블록만 연다. 이미지 토큰 = vision_start/end
    사이 토큰 (src.segments). 텍스트 질의 행은 바뀌지 않는다.
  - 적용 층: 언어 모델의 짝수 번째 층 (0, 2, 4, …). 나머지 층은 그대로 causal.
  - 계산은 intervene.py 와 같이 sdpa (fp32 누적). σ=0 이면 바닐라(sdpa)와 같다 (tests/test_sofa.py).

    python -m src.sofa --model qwen2.5-vl-7b --sigma 0.5 --questions data/splits/coco2017_seed1/val.jsonl \
        --out results/sofa/raw/sofa_s1_val_qwen7b_sig0.50.csv
"""
from __future__ import annotations

import argparse
import time
import traceback

from .data import load_config


def layer_rule(rule: str, n_layers: int) -> set[int]:
    if rule == "even":
        return set(range(0, n_layers, 2))
    if rule == "odd":
        return set(range(1, n_layers, 2))
    if rule == "all":
        return set(range(n_layers))
    raise ValueError(rule)


def additive_mask(attention_mask, query, Lq, Lk):
    """attention 함수에 들어온 마스크를 [1,1,Lq,Lk] 덧셈 마스크로 (intervene.py 와 같은 규칙)."""
    import torch
    fmin = torch.finfo(query.dtype).min
    if attention_mask is None:
        m = torch.zeros(1, 1, Lq, Lk, dtype=query.dtype, device=query.device)
        return m.masked_fill(torch.ones(Lq, Lk, dtype=torch.bool, device=query.device).triu(1), fmin)
    if attention_mask.dtype == torch.bool:
        m = torch.zeros(attention_mask.shape, dtype=query.dtype, device=query.device)
        return m.masked_fill(~attention_mask, fmin)
    return attention_mask[:, :, :, :Lk].clone()


def bidir_mask(m, spans):
    """causal 덧셈 마스크 m 에서 이미지 i 질의 → 이미지 j>i 키 블록을 연다 (0)."""
    b = m.clone()
    for i, (qs, qe) in enumerate(spans):
        for ks, ke in spans[i + 1:]:
            b[:, :, qs:qe, ks:ke] = 0
    return b


class SoftAttention:
    """with SoftAttention(vlm, sigma, layers) as sofa: sofa.set_spans(spans); vlm.forward_last_logits(inputs)"""

    def __init__(self, vlm, sigma: float, layers: set[int]):
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        self.vlm, self.sigma, self.layers = vlm, float(sigma), layers
        self._registry = ALL_ATTENTION_FUNCTIONS
        self.spans: list[tuple[int, int]] | None = None
        self.n_applied = 0

    def __enter__(self):
        reg = self._registry
        self._had_local = "eager" in reg._local_mapping
        self._prev_local = reg._local_mapping.get("eager")
        reg["eager"] = self._wrapped
        return self

    def __exit__(self, *exc):
        reg = self._registry
        if self._had_local:
            reg["eager"] = self._prev_local
        else:
            del reg["eager"]

    def set_spans(self, spans):
        self.spans = list(spans)
        self.n_applied = 0

    def _wrapped(self, module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        base = self._registry._global_mapping["sdpa"]
        apply = (self.sigma != 0.0 and self.spans is not None and len(self.spans) > 1
                 and self.vlm.is_text_attention(module) and module.layer_idx in self.layers)
        if not apply:
            return base(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kwargs)
        if query.shape[0] != 1:
            raise ValueError("SoFA supports batch size 1 only")
        Lq, Lk = query.shape[2], key.shape[2]
        if Lq != Lk:
            raise ValueError(f"query len {Lq} != key len {Lk} (KV cache in use?)")
        mc = additive_mask(attention_mask, query, Lq, Lk)
        mb = bidir_mask(mc, self.spans)
        out_b, _ = base(module, query, key, value, mb, scaling=scaling, dropout=dropout, **kwargs)
        self.n_applied += 1
        if self.sigma == 1.0:
            return out_b, None
        out_c, _ = base(module, query, key, value, mc, scaling=scaling, dropout=dropout, **kwargs)
        return (1.0 - self.sigma) * out_c + self.sigma * out_b, None


def main(argv=None):
    from .run_eval import COLUMNS, score_from_logits, select_questions
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--questions", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sigma", type=float, required=True)
    ap.add_argument("--layers", default="even", choices=["even", "odd", "all"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)

    from .io_utils import ResumableCsvWriter
    from .models import load_images, load_model
    cfg = load_config(args.config)
    mc = cfg["model"]
    qs = select_questions(args.questions, args.limit)
    cols = COLUMNS + ["sigma", "sofa_layers", "n_layers_applied"]
    with ResumableCsvWriter(args.out, cols, flush_every=50) as w:
        todo = [q for q in qs if q["qid"] not in w.done]
        print(f"{len(qs)} questions, {len(todo)} to run, sigma={args.sigma} layers={args.layers}", flush=True)
        if not todo:
            return
        vlm = load_model(args.model, attn_impl="eager", dtype=mc.get("dtype", "bfloat16"),
                         max_pixels=mc.get("max_pixels"), min_pixels=mc.get("min_pixels"), device=args.device)
        layers = layer_rule(args.layers, vlm.num_layers)
        t0, n_err = time.time(), 0
        with SoftAttention(vlm, args.sigma, layers) as sofa:
            for i, q in enumerate(todo, 1):
                try:
                    inputs = vlm.build_inputs(load_images(q["image_paths"], cfg["coco"]["root"]), q["question"])
                    sofa.set_spans(vlm.segments(inputs).image_spans)
                    logits = vlm.forward_last_logits(inputs)
                    row = score_from_logits(vlm, logits, q, inputs)
                    row.update(sigma=args.sigma, sofa_layers=args.layers, n_layers_applied=sofa.n_applied)
                    w.write(row)
                except Exception:
                    n_err += 1
                    print(f"[error] {q['qid']}\n{traceback.format_exc()}")
                    if n_err > 20:
                        raise RuntimeError("too many errors, aborting")
                if i % 100 == 0 or i == len(todo):
                    print(f"{i}/{len(todo)}  {(time.time() - t0) / i:.2f}s/q  errors={n_err}", flush=True)


if __name__ == "__main__":
    main()
