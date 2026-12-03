"""토큰 수 통제 (docs/token_control.md): 픽셀 예산 -> 사진당 토큰 수, 설정 파일, 처리기까지 전달되는지."""
import json
from pathlib import Path

import pytest

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import make_token_cells as T  # noqa: E402


def test_budget_gives_expected_tokens():
    transformers = pytest.importorskip("transformers")
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
    for name, k in {**T.K, "k1": 1.0}.items():
        p = T.pixels(name)
        for h, w in ((480, 640), (640, 480), (427, 640), (640, 640), (333, 500)):
            H, W = smart_resize(h, w, factor=28, min_pixels=p, max_pixels=p)
            tok = H * W // (28 * 28)
            assert 0.8 * 256 * k <= tok <= 1.15 * 256 * k, (name, h, w, tok)     # 예산 k 배 -> 토큰도 약 k 배


def test_config_files_change_only_resolution():
    yaml = pytest.importorskip("yaml")
    base = yaml.safe_load(Path("configs/default.yaml").read_text(encoding="utf-8"))
    for name in T.K:
        c = yaml.safe_load(Path(f"configs/tok_{name}.yaml").read_text(encoding="utf-8"))
        assert c["model"]["max_pixels"] == c["model"]["min_pixels"] == T.pixels(name)
        c["model"]["max_pixels"], c["model"]["min_pixels"] = base["model"]["max_pixels"], base["model"]["min_pixels"]
        assert c == base                                                          # 해상도 두 줄만 다르다


def test_cells_cover_both_arms():
    man = json.loads(Path("data/tokctl/cells.json").read_text())
    arms = {(c["arm"], c["N"], c["k"]) for c in man["cells"]}
    assert arms == set(T.CELLS) and len([c for c in man["cells"] if c["arm"] == "main"]) == 4
    assert [n for n, _ in T.DIAG["main"]] == [2, 4, 6, 8] == [n for n, _ in T.DIAG["aux"]]
    assert T.DIAG["main"][-1] == (8, "k1") and T.DIAG["aux"][0] == (2, "k1")      # 양쪽 대각선의 한 끝은 기존 결과


def test_size_reaches_processor_with_tiny_model():
    """설정의 min_pixels = max_pixels 가 처리기에 전달되면 작은 사진도 커져 토큰 수가 예산을 따른다."""
    pytest.importorskip("torch")
    from PIL import Image

    from tests.tiny_qwen import make_tiny_vlm
    vlm = make_tiny_vlm(attn_impl="sdpa")
    img = [Image.new("RGB", (640, 480), "gray")]
    n = {}
    for name in ("k1", "k2", "k4", "k025"):
        p = T.pixels(name)
        vlm.size = {"longest_edge": p, "shortest_edge": p}
        n[name] = int(vlm.segments(vlm.build_inputs(img, "Is there a dog in the image?")).n_tokens()[0])
    assert n["k1"] == 234 and n["k2"] == 540 and n["k4"] == 1036 and n["k025"] in range(54, 65)
