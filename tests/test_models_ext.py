"""Qwen 계열이 아닌 모델 (src/models_ext.py). 가중치 없이 처리기와 작은 무작위 모델로 CPU 에서 확인한다.
처리기·config 가 HF 캐시에 없으면 건너뛴다."""
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
from PIL import Image  # noqa: E402

from src import models as M  # noqa: E402
from src.models_ext import EXT_FAMILY, EXT_REGISTRY, SPECS, ExtVLM  # noqa: E402

IDEFICS, GEMMA = "HuggingFaceM4/Idefics3-8B-Llama3", "google/gemma-4-12B-it"
Q = "Is there a dog in all 2 images? Please answer with Yes or No."


def cached(rid):
    try:
        return (transformers.AutoConfig.from_pretrained(rid, local_files_only=True),
                transformers.AutoProcessor.from_pretrained(rid, local_files_only=True))
    except Exception as e:
        pytest.skip(f"{rid} config/processor not cached: {type(e).__name__}")


def tiny(family):
    rid = IDEFICS if family == "idefics3" else GEMMA
    cfg, proc = cached(rid)
    t = cfg.text_config
    t.hidden_size, t.intermediate_size, t.num_attention_heads, t.num_key_value_heads, t.head_dim = 64, 128, 4, 2, 16
    if family == "idefics3":
        t.num_hidden_layers = 2
        v = cfg.vision_config
        v.hidden_size, v.intermediate_size, v.num_hidden_layers, v.num_attention_heads = 64, 128, 2, 4
        cls = transformers.Idefics3ForConditionalGeneration
    else:
        t.num_hidden_layers, t.layer_types = 6, t.layer_types[:6]          # sliding 5 + full 1 을 그대로 둔다
        if hasattr(t, "global_head_dim"):
            t.global_head_dim = 16
        cls = transformers.Gemma4UnifiedForConditionalGeneration
    torch.manual_seed(0)
    return ExtVLM(f"tiny-{family}", rid, family, device="cpu", model=cls._from_config(cfg, dtype=torch.float32), processor=proc)


def test_registry_points_to_ext_class():
    for name, (fam, rid) in EXT_REGISTRY.items():
        assert M.MODEL_REGISTRY[name] == M.ModelSpec(fam, rid) and EXT_FAMILY[fam] is ExtVLM and fam in SPECS
    assert all(n in M.MODEL_REGISTRY for n in ("qwen2.5-vl-7b", "internvl3-8b"))          # 기존 등록은 그대로
    assert "idefics3" not in M._FAMILY and M._FAMILY["qwen2_5_vl"] is M.QwenVL25


def test_idefics3_prompt_and_answer_token():
    _, p = cached(IDEFICS)
    tok = p.tokenizer
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": Q}]}]
    text = p.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    assert text.endswith("<end_of_utterance>\nAssistant:")
    for w in ("Yes", "No"):                                   # "Assistant: Yes" 의 마지막 토큰은 공백이 붙은 변형
        assert tok(text + " " + w, add_special_tokens=False).input_ids[-1] == tok(" " + w, add_special_tokens=False).input_ids[0]
    imgs = [[Image.new("RGB", (640, 480), "gray"), Image.new("RGB", (480, 640), "white")]]
    img_id = tok.convert_tokens_to_ids("<image>")
    n_split = p(text=[text], images=imgs, return_tensors="pt")["input_ids"][0].tolist().count(img_id)
    n_one = p(text=[text], images=imgs, return_tensors="pt", do_image_splitting=False)["input_ids"][0].tolist().count(img_id)
    assert n_one == 2 * 169 and n_split > 4 * n_one           # 분할을 끄면 사진당 169, 켜면 여러 조각


def test_gemma4_prompt_answer_token_and_budget():
    cfg, p = cached(GEMMA)
    tok = p.tokenizer
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": Q}]}]
    text = p.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    assert text.endswith("<|turn>model\n<|channel>thought\n<channel|>")                   # 생각 모드 꺼짐 = 빈 생각 구간
    for w in ("Yes", "No"):                                   # 그 뒤의 첫 토큰은 공백 없는 변형
        assert tok(text + w, add_special_tokens=False).input_ids[-1] == tok(w, add_special_tokens=False).input_ids[0]
    assert cfg.text_config.final_logit_softcapping == 30.0 and cfg.text_config.sliding_window == 1024
    imgs = [[Image.new("RGB", (640, 480), "gray"), Image.new("RGB", (480, 640), "white")]]
    img_id = tok.convert_tokens_to_ids("<|image|>")
    for budget in (140, 280, 560):
        ids = p(text=[text], images=imgs, return_tensors="pt", max_soft_tokens=budget)["input_ids"][0].tolist()
        assert 0.85 * budget <= ids.count(img_id) / 2 <= budget


@pytest.mark.parametrize("family,per_image", [("idefics3", 169), ("gemma4", 266), ("gemma4_t140", 130)])
def test_wrapper_matches_reference_forward(family, per_image):
    vlm = tiny(family)
    imgs = [Image.new("RGB", (640, 480), "gray"), Image.new("RGB", (480, 640), "white")]
    x = vlm.build_inputs(imgs, Q)
    assert vlm.segments(x).n_tokens().tolist() == [per_image, per_image]
    chk = vlm.self_check(x, atol=1e-4)                        # fp32 경로(softcap 포함) = 모델 기본 forward
    assert chk["ok"] and chk["m_fp32"] == pytest.approx(chk["m_ref"], abs=1e-5)
    at, space = vlm.answer_tokens, SPECS[family]["space"]
    assert (at.yes, at.no) == ((at.variants[" Yes"], at.variants[" No"]) if space else (at.variants["Yes"], at.variants["No"]))
    lg = vlm.forward_last_logits(x)
    assert vlm.get_yes_no_logits(x) == pytest.approx((float(lg[at.yes]), float(lg[at.no])))
    one = vlm.build_inputs(imgs[:1], "Is there a dog in the image? Please answer with Yes or No.")   # 단일 사진 (per_image 경로)
    assert vlm.segments(one).n_images == 1


def test_run_eval_row_with_ext_model():
    from src.run_eval import COLUMNS, score_from_logits
    vlm = tiny("idefics3")
    imgs = [Image.new("RGB", (64, 48), c) for c in ("red", "blue")]
    q = dict(qid="x", pair_id="p", cls="dog", N=2, qtype="forall_no", answer="No", image_ids=[1, 2], present_positions=[0],
             absent_positions=[1], area_ratios=[0.1, 0.0], question=Q)
    x = vlm.build_inputs(imgs, q["question"])
    row = score_from_logits(vlm, vlm.forward_last_logits(x), q, x)
    assert set(row) == set(COLUMNS) and row["n_image_tokens"] == [169, 169] and row["m"] == pytest.approx(row["logit_yes"] - row["logit_no"])
    assert row["logit_yes"] == pytest.approx(row["logit_yes_space"])          # 이 모델의 답 토큰은 공백 변형이다


def test_pilot_reports_variant_and_self_check():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import pilot_ext as P
    vlm = tiny("gemma4_t140")
    qs = [dict(qid="a", cls="dog", N=2, image_ids=[1, 2], image_paths=["a.jpg", "b.jpg"], present_positions=[0], qtype="forall_no"),
          dict(qid="b", cls="cat", N=2, image_ids=[3, 4], image_paths=["c.jpg", "d.jpg"], present_positions=[1], qtype="forall_no")]
    items, prompts = P.pick_items(qs, 4)
    assert [it["present"] for it in items] == [1, 1, 0, 0] and all("in the image?" in prompts[it["key"]] for it in items)
    res = P.run_pilot(vlm, items, prompts, lambda p: Image.new("RGB", (96, 72), "gray"))
    assert res["n"] == 4 and 0 <= res["top1_primary_share"] <= 1 and res["self_check"]["ok"] and len(res["rows"][0]["n_image_tokens"]) == 1
    assert res["ok"] == (res["top1_primary_share"] >= 0.9)          # 무작위 가중치라 보통 실패로 판정된다 (판정 규칙만 확인)
