"""Qwen 계열이 아닌 언어 모델을 쓰는 VLM (docs/nonqwen_models.md). 바닐라(run_eval)와 사진별 분해(per_image)만 지원한다.

    idefics3-8b      HuggingFaceM4/Idefics3-8B-Llama3   (Llama 3.1 8B, 비전 인코더 있음)
    gemma4-12b       google/gemma-4-12B-it              (Gemma 4, 비전 인코더 없음, 사진당 토큰 예산 280)
    gemma4-12b-t140  같은 모델, 사진당 토큰 예산 140 (1,024토큰 창 점검용)

처리기만으로 확인한 사실 (2026-12-04, transformers 5.22.2. tests/test_models_ext.py 에서 다시 확인한다)
  idefics3
    - 대화 형식: "<|begin_of_text|>User:<image>…질문<end_of_utterance>\nAssistant:" 로 끝난다.
      "Assistant: Yes" 는 […, ":", " Yes"] 로 나뉜다 -> **첫 답 토큰은 공백이 붙은 변형** (" Yes" / " No").
    - 기본값은 사진 분할(do_image_splitting=True)이라 사진 한 장이 여러 조각이 된다. 분할을 끄면 사진당 <image> 토큰 169개로 고정.
    - 처리기를 기본 방식으로 부르면 "<|begin_of_text|>" 가 두 번 들어간다 (template 한 번 + 토크나이저 한 번). 공식 사용법 그대로 둔다.
  gemma4 (Unified)
    - 대화 형식: "…<turn|>\n<|turn>model\n<|channel>thought\n<channel|>" 로 끝난다 (생각 모드 꺼짐 = 빈 생각 구간).
      그 뒤에 답이 바로 온다 -> **첫 답 토큰은 공백 없는 변형** ("Yes" / "No").
    - 사진당 토큰 수는 예산(max_soft_tokens) 이하에서 가로세로 비율에 따라 정해진다 (예: 640×480, 예산 280 -> 266개).
    - 설정: final_logit_softcapping = 30, sliding_window = 1024 (48층 중 6층마다 한 번만 전체 attention).
서버에서 확인할 것 (다중 사진 결과를 보기 전, 단일 사진 질문만으로)
  - self_check(): fp32 로 다시 계산한 마지막 위치 logit 이 모델의 기본 forward 와 같은 최상위 토큰을 내는지.
  - 단일 사진 질문 20개의 최상위 토큰이 위에서 정한 답 토큰 변형인지 (run_eval 출력의 top1_token).
"""
from __future__ import annotations

import numpy as np

from .models import AnswerTokens, BaseVLM, _single_token_id
from .segments import Segments

# 계열 -> (첫 답 토큰이 공백 변형인가, 사진 토큰, 처리기 호출 인자)
SPECS = {
    "idefics3": dict(space=True, image_token="<image>", call_kw={"do_image_splitting": False}),
    "gemma4": dict(space=False, image_token="<|image|>", call_kw={"max_soft_tokens": 280}),
    "gemma4_t140": dict(space=False, image_token="<|image|>", call_kw={"max_soft_tokens": 140}),
}


class ExtVLM(BaseVLM):
    takes_family = True      # load_model 이 (name, hf_id, family, …) 로 부른다

    def __init__(self, name: str, hf_id: str, family: str, attn_impl: str = "sdpa", dtype: str = "bfloat16",
                 max_pixels=None, min_pixels=None, device: str = "cuda", model=None, processor=None,
                 image_labels: bool = False):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        if family not in SPECS:
            raise ValueError(family)
        self._torch = torch
        self.family, self.name, self.hf_id, self.device = family, name, hf_id, device
        self.image_labels = image_labels
        spec = SPECS[family]
        if model is None:
            model = AutoModelForImageTextToText.from_pretrained(
                hf_id, dtype=getattr(torch, dtype), attn_implementation=attn_impl, device_map=device)
        self.model = model.eval()
        self.processor = processor if processor is not None else AutoProcessor.from_pretrained(hf_id)
        tok = self.processor.tokenizer
        self._call_kw = dict(spec["call_kw"])
        # run_eval 은 size["longest_edge"] 를 max_pixels 열에 적는다. 이 모델들은 픽셀 예산이 아니라 아래 값으로 해상도가 정해진다
        self.size = {"longest_edge": self._call_kw.get("max_soft_tokens", 364 * 364), "shortest_edge": None}
        self.image_token_id = tok.convert_tokens_to_ids(spec["image_token"])
        if self.image_token_id in (None, tok.unk_token_id):
            raise ValueError(f"image token {spec['image_token']!r} not in tokenizer")
        ids = {s: _single_token_id(tok, s) for s in ("Yes", "No", " Yes", " No", "yes", "no")}
        yes, no = (ids[" Yes"], ids[" No"]) if spec["space"] else (ids["Yes"], ids["No"])
        self.answer_tokens = AnswerTokens(yes=yes, no=no, variants=ids)
        cfg = self.model.config
        self._softcap = getattr(getattr(cfg, "text_config", cfg), "final_logit_softcapping", None)
        print(f"[{name}] family={family} Yes={yes} No={no} ({'공백 변형' if spec['space'] else '공백 없는 변형'}) "
              f"call_kw={self._call_kw} softcap={self._softcap} attn={attn_impl}")

    def chat_text(self, n_images: int, question: str) -> str:
        if self.image_labels:
            content = []
            for i in range(n_images):
                content += [{"type": "text", "text": f"Image {i + 1}: "}, {"type": "image"}]
            content.append({"type": "text", "text": "\n" + question})
        else:
            content = [{"type": "image"} for _ in range(n_images)] + [{"type": "text", "text": question}]
        return self.processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)

    def build_inputs(self, images, question: str) -> dict:
        text = self.chat_text(len(images), question)
        inputs = self.processor(text=[text], images=[list(images)], return_tensors="pt", **self._call_kw)
        return inputs.to(self.model.device)

    def _logits_fp32(self, hidden):
        torch = self._torch
        if getattr(self, "_lm_head_fp32", None) is None:
            self._lm_head_fp32 = self.model.lm_head.weight.detach().float()
        logits = torch.nn.functional.linear(hidden.float(), self._lm_head_fp32)
        if self._softcap:          # Gemma: forward 가 lm_head 뒤에 tanh 로 logit 을 누른다. 같은 변환을 fp32 로 적용
            logits = torch.tanh(logits / self._softcap) * self._softcap
        return logits

    def forward_last_logits(self, inputs):
        """본체는 모델 dtype, 마지막 위치의 lm_head 만 fp32 (src.models 의 다른 모델과 같은 방식)."""
        with self._torch.inference_mode():
            hidden = self.model.model(**inputs, use_cache=False)[0][0, -1]
            return self._logits_fp32(hidden).cpu()

    def self_check(self, inputs, atol: float = 0.5) -> dict:
        """fp32 경로와 모델 기본 forward 의 마지막 위치 logit 비교. 최상위 토큰이 같고 차이가 atol 안이어야 한다."""
        with self._torch.inference_mode():
            ref = self.model(**inputs, use_cache=False).logits[0, -1].float().cpu()
        mine = self.forward_last_logits(inputs)
        at = self.answer_tokens
        out = dict(top1_same=bool(int(ref.argmax()) == int(mine.argmax())), max_abs_diff=float((ref - mine).abs().max()),
                   m_ref=float(ref[at.yes] - ref[at.no]), m_fp32=float(mine[at.yes] - mine[at.no]))
        out["ok"] = out["top1_same"] and out["max_abs_diff"] <= atol
        return out

    def segments(self, inputs) -> Segments:
        ids = inputs["input_ids"][0].tolist()
        runs: list[list[int]] = []
        for i, t in enumerate(ids):
            if t == self.image_token_id:
                if runs and runs[-1][1] == i:
                    runs[-1][1] = i + 1
                else:
                    runs.append([i, i + 1])
        spans = [(a, b) for a, b in runs]
        n = len(spans)
        labels = np.full(len(ids), n, dtype=np.int64)       # 사진 밖은 모두 text 로 둔다 (attention 분석은 하지 않는다)
        for j, (a, b) in enumerate(spans):
            labels[a:b] = j
        return Segments(spans, labels, n)

    def is_text_attention(self, module) -> bool:
        raise NotImplementedError("attention 분석은 이 모델들에서 하지 않는다 (docs/nonqwen_models.md)")

    @property
    def num_layers(self) -> int:
        return self.model.config.text_config.num_hidden_layers

    @property
    def num_heads(self) -> int:
        return self.model.config.text_config.num_attention_heads


EXT_REGISTRY = {
    "idefics3-8b": ("idefics3", "HuggingFaceM4/Idefics3-8B-Llama3"),
    "gemma4-12b": ("gemma4", "google/gemma-4-12B-it"),
    "gemma4-12b-t140": ("gemma4_t140", "google/gemma-4-12B-it"),
}
EXT_FAMILY = {fam: ExtVLM for fam in SPECS}
