"""src/cot_long.py: 생성 상한만 바꾼 일반 단계별 추론. 기존 src.cot_eval 의 Z 와 같은 프롬프트·생성·점수인지 (아주 작은 무작위 모델)."""
import json
import math

import pytest

from src import cot_eval as C
from src import cot_long as L


def q(qtype="forall_no", n=3, present=(0, 2), cls="dog"):
    return dict(qid=f"{cls}_N{n}_{qtype}_0000", pair_id=f"{cls}_N{n}_pair0000", cls=cls, N=n, qtype=qtype,
                question=f"Is there a {cls} in all {n} images?" + C.SUFFIX, answer="Yes" if qtype.endswith("yes") else "No",
                image_ids=list(range(n)), present_positions=list(present), absent_positions=[k for k in range(n) if k not in present])


def test_same_as_cot_eval_when_cap_is_same():
    pytest.importorskip("torch")
    from PIL import Image

    from tests.tiny_qwen import make_tiny_vlm
    vlm = make_tiny_vlm(attn_impl="sdpa")
    imgs = [Image.new("RGB", (96, 72), c) for c in ("red", "green", "blue")]
    x = q()
    old = C.run_item(vlm, x, imgs, "Z")
    new = L.run_item(vlm, x, imgs, C.Z_MAX_NEW)
    assert new["gen_text"] == old["gen_text"] and new["n_gen_tokens"] == old["n_gen_tokens"]        # 같은 생성
    assert new["m"] == pytest.approx(old["m"], abs=1e-5) and new["m_nospace"] == pytest.approx(old["m_nospace"], abs=1e-5)
    assert new["forced"] == old["format_fail"] and new["top1_token"] == old["top1_token"]
    assert set(L.COLUMNS) >= set(new)
    ids = json.loads(new["gen_token_ids"])
    assert len(ids) == new["n_gen_tokens"] and new["finish_reason"] in ("eos", "length", "other")
    assert new["m"] == pytest.approx(new["logit_yes_space"] - new["logit_no_space"], abs=1e-6) and math.isfinite(new["m"])
    assert new["case"] in ("자연 완료", "답 없음", "붙여 읽음") and (new["case"] == "붙여 읽음") == bool(new["forced"])
    assert new["repetition_penalty"] == vlm.model.generation_config.repetition_penalty


def test_cap_changes_only_length():
    pytest.importorskip("torch")
    from PIL import Image

    from tests.tiny_qwen import make_tiny_vlm
    vlm = make_tiny_vlm(attn_impl="sdpa")
    imgs = [Image.new("RGB", (96, 72), c) for c in ("red", "green")]
    x = q("forall_yes", n=2, present=(0, 1))
    short, long = L.run_item(vlm, x, imgs, 8), L.run_item(vlm, x, imgs, 24)
    a, b = json.loads(short["gen_token_ids"]), json.loads(long["gen_token_ids"])
    assert len(a) <= 8 and len(b) <= 24 and b[: len(a)] == a                                          # 탐욕적 생성: 긴 쪽이 짧은 쪽으로 시작한다
    assert short["n_prompt_tokens"] == long["n_prompt_tokens"]
    if short["finish_reason"] == "length":
        assert len(a) == 8


def test_encode_ext_family_nests_images(monkeypatch):
    """Idefics3·Gemma 4 (takes_family) 는 사진 목록을 한 겹 더 감싸고 그 모델의 호출 인자를 넘긴다. 기존 모델은 src.cot_eval.encode 그대로."""
    calls = {}

    class Out(dict):
        def to(self, dev):
            calls["dev"] = dev
            return self

    class Proc:
        def __call__(self, **kw):
            calls["kw"] = kw
            return Out()

    class Model:
        device = "cpu"

    class Ext:
        takes_family = True
        processor, model, _call_kw = Proc(), Model(), {"max_soft_tokens": 280}

    imgs = ["a", "b", "c"]
    L.encode(Ext(), imgs, "T")
    assert calls["kw"] == dict(text=["T"], images=[imgs], return_tensors="pt", max_soft_tokens=280) and calls["dev"] == "cpu"

    seen = []
    monkeypatch.setattr(C, "encode", lambda v, i, t: seen.append((v, i, t)) or "X")

    class Old:
        _call_kw = {}

    o = Old()
    assert L.encode(o, imgs, "T") == "X" and seen == [(o, imgs, "T")]
