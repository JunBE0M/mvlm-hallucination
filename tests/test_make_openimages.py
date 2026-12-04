"""scripts/make_openimages.py 의 문항 생성 규칙 (사진·주석 파일 없이, 만든 풀로 확인)."""
import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import make_openimages as mo  # noqa: E402
import make_polarity as mp  # noqa: E402


@pytest.fixture(scope="module")
def pools():
    P = {c: [f"{c[:2]}p{i:04d}" for i in range(40)] for c in mo.CLASSES}
    Nn = {c: [f"{c[:2]}n{i:04d}" for i in range(30)] for c in mo.CLASSES}
    area = {c: {i: 0.25 for i in P[c]} for c in mo.CLASSES}
    return P, Nn, area


def test_descendants():
    tree = {"LabelName": "root", "Subcategory": [{"LabelName": "a", "Subcategory": [{"LabelName": "b"}], "Part": [{"LabelName": "c", "Subcategory": [{"LabelName": "d"}]}]},
                                                  {"LabelName": "e"}]}
    assert sorted(mo.descendants(tree, "a")) == ["b", "c", "d"]
    assert mo.descendants(tree, "e") == [] and mo.descendants(tree, "none") == []


def test_flickr_id():
    assert mo.flickr_id("https://c5.staticflickr.com/1/125/321313101_baa21bff91_o.jpg") == "321313101"
    assert mo.flickr_id("http://farm4.staticflickr.com/3153/2970773875_164f0c0b83_z.jpg") == "2970773875"
    assert mo.flickr_id("") is None


def test_balanced_positions():
    import random
    for N in mo.NS:
        pos = mo.balanced_positions(60, N, random.Random(N))
        cnt = Counter(pos)
        assert len(cnt) == N and max(cnt.values()) - min(cnt.values()) <= 1


def test_bundles_and_records(pools):
    P, Nn, area = pools
    B = mo.base_bundles(1, P, Nn)
    n_cell = len(mo.CLASSES) * len(mo.NS) * mo.N_PAIRS
    assert len(B) == n_cell * 4                       # 칸마다 SA 쌍 5개 + SB 쌍 5개, 쌍마다 묶음 2개
    by = {}
    for b in B:
        by.setdefault(b["pol_pair"], []).append(b)
        assert len(set(b["ids"])) == b["N"]
    for pid, (a, b) in by.items():
        diff = [k for k in range(a["N"]) if a["ids"][k] != b["ids"][k]]
        assert diff == [a["decisive_pos"]] == [b["decisive_pos"]]
        n_pres = sorted(sum(i in area[x["cls"]] for i in x["ids"]) for x in (a, b))
        assert n_pres == ([a["N"] - 1, a["N"]] if a["set"] == "SA" else [0, 1])
    assert len({(b["cls"], tuple(sorted(b["ids"]))) for b in B}) == len(B)     # 같은 묶음은 한 번만
    for st in ("SA", "SB"):
        for N in mo.NS:
            cnt = Counter(b["decisive_pos"] for b in B if b["set"] == st and b["N"] == N and b["comp"] in ("allP", "oneP"))
            assert len(cnt) == N and max(cnt.values()) - min(cnt.values()) <= 1
    assert mo.base_bundles(1, P, Nn) == B and mo.base_bundles(2, P, Nn) != B     # seed 가 같으면 같은 문항

    main, ext = mo.records(1, B, area, "main"), mo.records(1, B, area, "extreme")
    assert len(main) == n_cell * 8 and len(ext) == n_cell * 4
    assert Counter(r["qform"] for r in main) == {q: n_cell * 2 for q in ("all", "notall_a", "any", "none_a")}
    for r in main + ext:
        n_pres = len(r["present_positions"])
        assert r["answer"] == mp.answer(r["family"], n_pres, r["N"])
        assert r["question"] == mp.TEMPLATES[r["qform"]].format(obj=r["cls"], N=r["N"]) + mp.SUFFIX      # COCO 극성 문항과 같은 문장
        assert all(isinstance(i, str) for i in r["image_ids"]) and r["image_paths"][0] == f"{mo.IMAGE_DIR}/{r['image_ids'][0]}.jpg"
    pairs = {}
    for r in main:
        pairs.setdefault((r["qform"], r["pol_pair"]), set()).add(r["answer"])
    assert all(v == {"Yes", "No"} for v in pairs.values())                        # 본 칸은 모두 Yes/No 최소 쌍
    assert {(r["qform"], r["comp"]) for r in ext} == mo.EXTREME


def test_small_pool_raises(pools):
    P, Nn, _ = pools
    with pytest.raises(RuntimeError):
        mo.base_bundles(1, P, {c: v[:5] for c, v in Nn.items()})
