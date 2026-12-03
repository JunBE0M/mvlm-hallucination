"""실행 기록 run.json (src/run_manifest.py): 필요한 항목이 모두 들어가는지."""
import json

import pytest

from src import run_manifest as R

PRED = "8e54060"       # 사전 예측 문서를 처음 커밋한 해시 (docs/PREREGISTRATION.md 3절)


def test_manifest_has_required_fields(tmp_path):
    out = tmp_path / "run.json"
    R.main(["--out", str(out), "--session", "t", "--pred_commit", PRED, "--questions", "data/polarity/polarity_s1_main.jsonl",
            "--models", "qwen2.5-vl-7b", "gemma4-12b", "--adapters", "ckpt/coco2017_s1_B_qwen7b_both/epoch1",
            "--configs", "configs/default.yaml", "configs/tok_k4.yaml", "--seeds", "1", "--allow_dirty"])
    m = json.loads(out.read_text())
    assert {"prediction_commit", "code_commit", "question_files", "models", "adapters", "libraries", "gpu", "seeds", "inference", "commands"} <= set(m)
    assert m["prediction_commit"]["hash"].startswith(PRED) and m["prediction_commit"]["has_index"]
    assert len(m["code_commit"]["hash"]) == 40 and isinstance(m["code_commit"]["clean"], bool)
    q = m["question_files"][0]
    assert q["n"] == 3600 and len(q["sha256"]) == 64
    assert [x["name"] for x in m["models"]] == ["qwen2.5-vl-7b", "gemma4-12b"] and m["models"][1]["hf_id"] == "google/gemma-4-12B-it"
    assert m["libraries"]["transformers"] and m["libraries"]["python"]
    c = m["inference"]["configs"]["configs/tok_k4.yaml"]
    assert c["max_pixels"] == c["min_pixels"] == 802816
    assert m["inference"]["generation"]["final_marker"] == "Final answer:" and m["seeds"]["data"] == [1]


def test_refuses_dirty_code_without_flag(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "code_commit", lambda: dict(hash="0" * 40, branch="b", committed="", clean=False, modified=["src/x.py"], untracked=[]))
    with pytest.raises(SystemExit):
        R.main(["--out", str(tmp_path / "run.json"), "--session", "t", "--pred_commit", PRED])
    assert not (tmp_path / "run.json").exists()


def test_unknown_prediction_commit_fails(tmp_path):
    with pytest.raises(Exception):
        R.main(["--out", str(tmp_path / "run.json"), "--session", "t", "--pred_commit", "deadbeefdeadbeef", "--allow_dirty"])
