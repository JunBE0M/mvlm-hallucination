"""C09 GPU 부분 준비: 기준 물체가 있는 사진(정답 검색)만 넣는 Oracle 입력 문항. 레포 루트에서 실행.
  data/vhs/oracle_orig.jsonl : 기준 사진만, 원문 질문 (For all images with X, do all/any of them contain Y?)
  data/vhs/oracle_ours.jsonl : 기준 사진만, 우리 학습 형식 (Is there a Y in all K images? / in any of the K images?)
qid 는 data/vhs/quant.jsonl 과 같다 (짝지은 비교용). 사진 순서는 원래 문항 안의 순서를 유지한다.
"""
import hashlib
import json

SUFFIX = " Please answer with Yes or No."
src = [json.loads(l) for l in open("data/vhs/quant.jsonl")]
out = {"orig": [], "ours": []}
for r in src:
    keep = sorted(r["anchor_positions"])
    K = len(keep)
    ids = [r["image_ids"][k] for k in keep]
    paths = [r["image_paths"][k] for k in keep]
    pres = [j for j, k in enumerate(keep) if k in set(r["present_positions"])]
    absn = [j for j in range(K) if j not in pres]
    ans = ("Yes" if len(pres) == K else "No") if r["family"] == "forall" else ("Yes" if pres else "No")
    assert ans == r["answer"], (r["qid"], ans, r["answer"])
    base = dict(qid=r["qid"], pair_id=r["qid"], cls=r["target"], N=K, qtype=r["qtype"], answer=r["answer"],
                image_ids=ids, image_paths=paths, present_positions=pres, absent_positions=absn,
                bench="visual_haystacks_oracle", family=r["family"], anchor=r["anchor"], target=r["target"],
                cluster=r["cluster"], N_full=r["N"], anchor_positions=list(range(K)))
    out["orig"].append({**base, "question": r["question_orig"] + SUFFIX, "variant": "oracle_orig"})
    q = (f"Is there a {r['target']} in all {K} images?" if r["family"] == "forall"
         else f"Is there a {r['target']} in any of the {K} images?")
    out["ours"].append({**base, "question": q + SUFFIX, "variant": "oracle_ours"})
for v, recs in out.items():
    p = f"data/vhs/oracle_{v}.jsonl"
    with open(p, "w") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    h = hashlib.sha256(open(p, "rb").read()).hexdigest()
    ks = [r["N"] for r in recs]
    print(p, len(recs), "문항, 사진 수", {k: ks.count(k) for k in sorted(set(ks))}, "sha256", h[:16])
    print("  예:", recs[0]["question"], "|", recs[1]["question"])
