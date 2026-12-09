"""src/sofa.py (SoFA 기준선) CPU 검증 — docs/sofa_baseline.md 3절."""
import math
import types

import pytest

torch = pytest.importorskip("torch")
from PIL import Image  # noqa: E402

from src.sofa import SoftAttention, additive_mask, bidir_mask, layer_rule  # noqa: E402


def test_layer_rule():
    assert layer_rule("even", 5) == {0, 2, 4}
    assert layer_rule("odd", 5) == {1, 3}


def test_bidir_mask_opens_only_later_image_blocks():
    L = 10
    q = torch.zeros(1, 1, L, 4)
    m = additive_mask(None, q, L, L)
    spans = [(1, 3), (4, 6), (7, 9)]
    b = bidir_mask(m, spans)
    fmin = torch.finfo(q.dtype).min
    opened = (b == 0) & (m == fmin)
    expect = torch.zeros(L, L, dtype=torch.bool)
    for i, (qs, qe) in enumerate(spans):
        for ks, ke in spans[i + 1:]:
            expect[qs:qe, ks:ke] = True
    assert torch.equal(opened[0, 0], expect)
    assert torch.equal(b[0, 0, 9:], m[0, 0, 9:])          # 텍스트 질의 행(마지막 이미지 뒤)은 그대로


@pytest.mark.parametrize("sigma", [0.0, 0.25, 1.0])
def test_wrapped_equals_manual_interpolation(sigma):
    torch.manual_seed(0)
    H, L, d = 2, 9, 4
    q, k, v = (torch.randn(1, H, L, d, dtype=torch.float32) for _ in range(3))
    spans = [(1, 3), (4, 6)]
    vlm = types.SimpleNamespace(is_text_attention=lambda mod: True)
    module = types.SimpleNamespace(layer_idx=0, is_causal=True, training=False, num_key_value_groups=1)
    sofa = SoftAttention(vlm, sigma, {0})
    sofa.set_spans(spans)
    out, _ = sofa._wrapped(module, q, k, v, None, scaling=1 / math.sqrt(d))
    mc = additive_mask(None, q, L, L)
    mb = bidir_mask(mc, spans)
    s = q @ k.transpose(-1, -2) / math.sqrt(d)
    a = (1 - sigma) * torch.softmax(s + mc, -1) + sigma * torch.softmax(s + mb, -1)
    ref = (a @ v).transpose(1, 2)                            # sdpa 래퍼 출력 형태 [B, L, H, d]
    assert torch.allclose(out, ref, atol=1e-5)
    assert torch.allclose(a.sum(-1), torch.ones(1, H, L), atol=1e-5)


@pytest.fixture(scope="module")
def tiny_pair():
    from tiny_qwen import make_tiny_vlm
    return make_tiny_vlm("eager", seed=0), make_tiny_vlm("sdpa", seed=0)


def _imgs(n):
    return [Image.new("RGB", (640, 480), (30 * i, 90, 160 - 20 * i)) for i in range(n)]


def test_sigma0_equals_vanilla_sdpa(tiny_pair):
    eager, sdpa = tiny_pair
    inp = eager.build_inputs(_imgs(3), "Is there a cat in all 3 images? Please answer with Yes or No.")
    ref = sdpa.forward_last_logits(inp)
    with SoftAttention(eager, 0.0, layer_rule("even", eager.num_layers)) as sofa:
        sofa.set_spans(eager.segments(inp).image_spans)
        got = eager.forward_last_logits(inp)
    assert sofa.n_applied == 0
    assert torch.allclose(got, ref, atol=1e-4)


def test_sigma_changes_logits_on_even_layers_only(tiny_pair):
    eager, _ = tiny_pair
    inp = eager.build_inputs(_imgs(3), "Is there a cat in all 3 images? Please answer with Yes or No.")
    layers = layer_rule("even", eager.num_layers)
    with SoftAttention(eager, 0.0, layers) as s0:
        s0.set_spans(eager.segments(inp).image_spans)
        base = eager.forward_last_logits(inp)
    with SoftAttention(eager, 1.0, layers) as s1:
        s1.set_spans(eager.segments(inp).image_spans)
        changed = eager.forward_last_logits(inp)
    assert s1.n_applied == len(layers)
    assert not torch.allclose(base, changed, atol=1e-6)
    with SoftAttention(eager, 1.0, layers) as s2:              # 사진 1장이면 이미지 사이 attention 이 없어 그대로
        inp1 = eager.build_inputs(_imgs(1), "Is there a cat in the image? Please answer with Yes or No.")
        s2.set_spans(eager.segments(inp1).image_spans)
        one = eager.forward_last_logits(inp1)
    with SoftAttention(eager, 0.0, layers) as s3:
        s3.set_spans(eager.segments(inp1).image_spans)
        one0 = eager.forward_last_logits(inp1)
    assert s2.n_applied == 0 and torch.allclose(one, one0, atol=1e-6)
