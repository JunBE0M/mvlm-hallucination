"""src/bench_muir.py: lmms-eval 프로토콜 재현, 변환·점검, 짝 단위 재추출, 판정, 작은 랜덤 모델로 생성 1회."""
import io
import json
import random
import re

import pytest

from src import bench_muir as bm


# ---------------------------------------------------------------- lmms-eval 원문 (커밋 757f015) 을 그대로 옮긴 참조 구현
def _ref_doc_to_text(doc):
    question, choices = doc["question"], doc["options"]
    options = [chr(ord("A") + i) for i in range(len(choices))]
    choices_str = "\n".join([f"{option}. {choice}" for option, choice in zip(options, choices)])
    return f"{question}\n{choices_str}" + "\nAnswer with the option's letter from the given choices directly."


def _ref_messages(doc, n_vis):
    text = _ref_doc_to_text(doc)
    segments = text.split("<image>")
    if len(segments) - 1 != n_vis:
        content = [{"type": "image", "i": k} for k in range(n_vis)]
        content.append({"type": "text", "text": text})
        return content
    content = []
    for i, segment in enumerate(segments):
        if segment:
            content.append({"type": "text", "text": segment})
        if i < n_vis:
            content.append({"type": "image", "i": i})
    return content


def _ref_filter(resp):
    m = re.compile(r"^\s*([A-Z])\.").match(resp)
    return m.group(1) if m else resp


def _ref_correct(pred, answer):
    return pred.lower().strip() == answer.lower().strip()


DOCS = [
    dict(question="<image> <image> How many tables are presented?", options=["5", "1", "None of the choices provided"]),
    dict(question="Which image shows a cat?", options=["<image>", "<image>", "None of the choices provided", "<image>"]),
    dict(question="<image> Which of the following images shares the same scene?",
         options=["<image>", "None of the choices provided", "<image>", "<image>", "<image>"]),
    dict(question="How many hands are there? <image> <image>", options=["Two", "Three", "Four", "None of the choices provided"]),
]


def _norm(seg):
    return [{"type": "image", "i": s["index"]} if s["type"] == "image" else s for s in seg]


@pytest.mark.parametrize("doc", DOCS)
def test_text_and_segments_match_lmms_eval(doc):
    text = bm.doc_to_text(doc["question"], doc["options"])
    assert text == _ref_doc_to_text(doc)
    n = text.count("<image>")
    seg, fb = bm.text_to_segments(text, n)
    assert not fb and _norm(seg) == _ref_messages(doc, n)
    assert [s["index"] for s in seg if s["type"] == "image"] == list(range(n))


def test_fallback_when_marker_count_differs():
    doc = DOCS[0]
    text = bm.doc_to_text(doc["question"], doc["options"])
    seg, fb = bm.text_to_segments(text, 3)
    assert fb and _norm(seg) == _ref_messages(doc, 3)


@pytest.mark.parametrize("resp", ["A", "A.", "A. 5", " B. foo", "b", "b.", "(A)", "The answer is A", "Yes", "C\n",
                                  "", "a", "E", "AB"])
def test_extract_and_score_match_lmms_eval(resp):
    ext = bm.extract(resp)
    assert ext == _ref_filter(resp)
    for ans in "ABCE":
        assert bm.is_correct(ext, ans) == _ref_correct(_ref_filter(resp), ans)


def test_valid_answer():
    assert bm.is_valid("A", "ABCD") and bm.is_valid(" c ", "ABCD") and bm.is_valid("a", "ABC")
    assert not bm.is_valid("E", "ABCD") and not bm.is_valid("Yes", "ABCD") and not bm.is_valid("(A)", "ABCD")
    assert not bm.is_valid("", "ABCD")


# ---------------------------------------------------------------- 변환과 점검
def _png(color):
    from PIL import Image
    b = io.BytesIO()
    Image.new("RGB", (32, 24), color).save(b, format="PNG")
    return b.getvalue()


def _fake_df():
    pd = pytest.importorskip("pandas")
    rows = []
    # 짝 (0, 1): 1이 답할 수 없음. 짝 (2, 3): 2가 답할 수 없음
    rows.append(dict(idx=0, task="Counting", image_relation="r", image_type="t",
                     question="<image> <image> How many?", options=["1", "2", "None of the choices provided"],
                     answer="B", image_list=[{"bytes": _png((1, 2, 3)), "path": None}, {"bytes": _png((4, 5, 6)), "path": None}],
                     counterpart_idx=1))
    rows.append(dict(idx=1, task="Counting", image_relation="r", image_type="t",
                     question="<image> <image> How many?", options=["1", "None of the choices provided", "3"],
                     answer="B", image_list=[{"bytes": _png((1, 2, 3)), "path": None}, {"bytes": _png((4, 5, 6)), "path": None}],
                     counterpart_idx=0))
    for i, ans in ((2, "C"), (3, "A")):
        opts = ["<image>", "<image>", "None of the choices provided"]
        rows.append(dict(idx=i, task="Image-Text Matching", image_relation="r", image_type="t",
                         question="Which image shows a dog?", options=opts, answer=ans,
                         image_list=[{"bytes": _png((9, 9, i)), "path": None}, {"bytes": _png((8, 8, i)), "path": None}],
                         counterpart_idx=5 - i))
    return pd.DataFrame(rows)


def test_build_records_and_check(tmp_path):
    recs = bm.build_records(_fake_df(), tmp_path / "bench" / "images", tmp_path / "bench")
    assert [r["answerable"] for r in recs] == [True, False, False, True]
    assert all((tmp_path / "bench" / p).exists() for r in recs for p in r["image_paths"])
    s = recs[2]["segments"]
    assert s[0] == {"type": "text", "text": "Which image shows a dog?\nA. "} and s[1] == {"type": "image", "index": 0}
    assert s[2] == {"type": "text", "text": "\nB. "} and recs[2]["letters"] == "ABC"
    assert bm.check_records(recs) == []
    recs[3]["counterpart_idx"] = 1
    assert bm.check_records(recs)


def test_convert_from_local_parquet(tmp_path):
    pytest.importorskip("pyarrow")
    pq = tmp_path / "pq"
    pq.mkdir()
    _fake_df().to_parquet(pq / "test-00000-of-00001.parquet")
    man = bm.convert(parquet_dir=str(pq), bench_dir=str(tmp_path / "bench"), data_dir=str(tmp_path / "data"))
    assert man["n_items"] == 4 and man["n_problems"] == 0 and man["n_answerable"] == 2
    recs = [json.loads(l) for l in open(tmp_path / "data" / "muirbench.jsonl")]
    assert [r["qid"] for r in recs] == ["0", "1", "2", "3"]


# ---------------------------------------------------------------- 짝 단위 재추출과 판정
def _fake_frames(n_pairs=30, seed=0, shift=None):
    pd = pytest.importorskip("pandas")
    rng = random.Random(seed)
    tasks = ["T1", "T2", "T3"]
    base = []
    for p in range(n_pairs):
        a, b = 2 * p, 2 * p + 1
        t = tasks[p % 3]
        base += [dict(qid=str(a), idx=a, counterpart_idx=b, task=t, answerable=True),
                 dict(qid=str(b), idx=b, counterpart_idx=a, task=t, answerable=False)]
    frames = {}
    for tag in bm.TAGS:
        rows = []
        for r in base:
            c = int(rng.random() < 0.6)
            if shift and tag in shift and rng.random() < shift[tag]:
                c = 0
            rows.append(dict(r, correct=c, valid=1, choice_correct=c, first_valid=1))
        frames[tag] = pd.DataFrame(rows)
    return frames


def test_pair_resamples_keep_task_counts():
    np = pytest.importorskip("numpy")
    pt = {k: ("T1" if k < 6 else "T2") for k in range(10)}
    keys, idx = bm.pair_resamples(pt, 50, seed=1)
    tasks = np.array([pt[k] for k in keys])
    assert idx.shape == (50, 10)
    assert ((tasks[idx] == "T1").sum(1) == 6).all()


def test_compare_identical_is_zero():
    frames = _fake_frames()
    frames["qwen7b_m2min"] = frames["qwen7b_vanilla"].copy()
    import pandas as pd
    base = frames["qwen7b_vanilla"]
    pt = pd.Series(base["task"].to_numpy(), index=bm.pair_keys(base)).groupby(level=0).first().to_dict()
    keys, idx = bm.pair_resamples(pt, 200)
    r = bm.compare(frames, "qwen7b_m2min", "qwen7b_vanilla", "correct", keys, idx, len(base))
    assert r["diff"] == 0 and r["lo"] == 0 and r["hi"] == 0


def test_judge_verdicts():
    frames = _fake_frames(shift={"qwen3b_m2min": 0.5})
    status = {t: "complete" for t in frames}
    verdicts, comps = bm.judge(frames, status, n_boot=200)
    assert len(verdicts) == 12 and {v["pred"] for v in verdicts} == {"P135", "P136", "P137"}
    v = next(v for v in verdicts if v["pred"] == "P136" and v["a"] == "qwen3b_m2min")
    assert v["diff"] < -3 and v["verdict"] == "틀림"
    v = next(v for v in verdicts if v["pred"] == "P137" and v["a"] == "qwen3b_m2min")
    assert v["diff"] == 0 and v["verdict"] == "맞음" and v["ci_above_thr"]
    status["internvl8b_m2mean"] = "incomplete (10/60, unresolved OOM 0)"
    verdicts, _ = bm.judge(frames, status, n_boot=50)
    v = next(v for v in verdicts if v["pred"] == "P135" and v["a"] == "internvl8b_m2min")
    assert v["verdict"].startswith("판정 불가")


def test_report_writes_files(tmp_path):
    frames = _fake_frames(n_pairs=6)
    raw = tmp_path / "raw"
    raw.mkdir()
    for t, df in frames.items():
        df.to_csv(raw / f"{t}.csv", index=False)
    txt = bm.report(str(raw), str(tmp_path / "ana"), n_boot=50)
    assert "P135" in txt and (tmp_path / "ana" / "predictions.csv").exists()
    # load_raw 는 기본 문항 수 2,600 기준이라 6쌍짜리 가짜 파일은 불완전 -> 판정 불가
    assert "판정 불가" in txt


# ---------------------------------------------------------------- 작은 랜덤 Qwen2.5-VL 로 입력 구성과 생성 1회
def test_tiny_generate_matches_forward():
    torch = pytest.importorskip("torch")
    from PIL import Image

    from tiny_qwen import make_tiny_vlm
    vlm = make_tiny_vlm("eager")
    doc = DOCS[1]
    text = bm.doc_to_text(doc["question"], doc["options"])
    seg, _ = bm.text_to_segments(text, 3)
    rec = dict(qid="9", idx=9, task="T", answerable=True, counterpart_idx=10, n_images=3, answer="B",
               letters="ABCD", segments=seg)
    images = [Image.new("RGB", (96, 80), (30 * i, 60, 90)) for i in range(3)]
    inputs = bm.build_inputs(vlm, rec, images)
    ids = inputs["input_ids"][0].tolist()
    assert ids.count(vlm.vision_start_id) == 3
    chat = vlm.processor.tokenizer.decode(ids)
    # 보기 글자 뒤에 그 보기의 이미지가 온다: "A. <|vision_start|>", "B. <|vision_start|>", "D. <|vision_start|>"
    for c in "ABD":
        assert f"{c}. <|vision_start|>" in chat
    assert "C. None of the choices provided" in chat
    resp, logits, n_gen = bm.generate_one(vlm, inputs, max_new_tokens=3)
    assert isinstance(resp, str) and 1 <= n_gen <= 3
    ref = vlm.forward_last_logits(inputs)
    assert torch.allclose(logits, ref, atol=1e-4)
    lids = bm.letter_ids(vlm.processor.tokenizer)
    row = bm.score_row(rec, resp, logits, n_gen, lids, vlm.processor.tokenizer)
    assert row["choice_pred"] in "ABCD" and row["logit_E"] is None
    assert row["first_valid"] == int(int(logits.argmax()) in {lids[c] for c in "ABCD"})
