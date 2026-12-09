"""scripts/make_pope.py 변환 규칙 (CPU). 실제 변환 결과가 있으면 수량도 확인한다 (docs/general_ability.md 1·8절)."""
import collections
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from make_pope import SUFFIX, obj_of, to_row  # noqa: E402


def test_obj_of():
    assert obj_of("Is there a snowboard in the image?") == "snowboard"
    assert obj_of("Is there an apple in the image?") == "apple"
    assert obj_of("Is there a dining table in the image?") == "dining table"
    assert obj_of("Is there an umbrella in the imange?") == "umbrella"   # POPE 원문 오타
    with pytest.raises(ValueError):
        obj_of("How many cats are there?")


def test_to_row():
    r = dict(question_id="12", question="Is there a dog in the image?", answer="no",
             image_source="COCO_val2014_000000310196", category="popular")
    x = to_row(r, train_ids={310196})
    assert x["qid"] == "pope-popular-0012" and x["N"] == 1 and x["qtype"] == "pope_popular"
    assert x["question"] == "Is there a dog in the image?" + SUFFIX
    assert x["answer"] == "No" and x["absent_positions"] == [0] and x["present_positions"] == []
    assert x["image_ids"] == [310196] and x["in_train_any"] is True
    assert x["image_paths"] == ["bench/pope/val2014/COCO_val2014_000000310196.jpg"]


@pytest.mark.skipif(not os.path.exists("data/pope/pope.jsonl"), reason="변환 결과 없음")
def test_converted_counts():
    rows = [json.loads(l) for l in open("data/pope/pope.jsonl")]
    assert len(rows) == 9000 and len({r["qid"] for r in rows}) == 9000
    c = collections.Counter((r["category"], r["answer"]) for r in rows)
    assert all(c[(k, a)] == 1500 for k in ("random", "popular", "adversarial") for a in ("Yes", "No"))
    assert sum(r["in_train_any"] for r in rows) == 1008
    assert len({r["image_ids"][0] for r in rows}) == 500
