# DAB를 우리 COCO 데이터로 평가 (1단계)

## Context
- 목표: MIHBench 논문의 완화 방법 **DAB(Dynamic Attention Balancing)**가 우리 통제 데이터(N=2–16, ∀와 ∃)에서 통하는지 확인한다. 기존 바닐라, M2, B 결과와 같은 문항으로 비교한다.
- 사용자 결정 (2026-11-28):
  - MIHBench보다 먼저 우리 데이터로 DAB를 평가한다.
  - 코드는 승인을 받은 뒤 작성한다.
  - 계획 문서는 `docs/`에 둔다.
- 우리 데이터에는 바닐라(`results/raw/e1_*.csv`, `e1big_*.csv`), M2(`m2_post_*`), B(held-out, 3개 모델), M1(`m1_single_*`)이 **이미 있다.** 새로 돌릴 것은 DAB뿐이다.
- **사전 예측** (결과를 보기 전에 기록):
  - P1: ∀ AUC 개선은 작다(M2보다 작다). N이 커질수록 효과가 줄어든다.
  - P2: ∃ AUC는 떨어진다. ∃에서 객체 있는 이미지로 쏠리던 attention을 DAB가 평평하게 만들기 때문이다.
  - P3: ∀ β는 0 근처(평균)에 그대로 머문다. ∃ β는 0 쪽으로 이동한다.

## 공식 DAB 공식 (원문 확인: github.com/pgtrece/DAB `Qwen2.5-VL/modeling_qwen2_5_vl.py` 790–834행)
- 위치: 모든 decoder 층의 attention에서, 마지막 이미지 뒤의 텍스트 query 행에만 적용한다. softmax 뒤 확률 P에 바로 더한다.
- 이미지 i의 몫 Sᵢ, 전체 T = ΣSᵢ, 평균 avg = T/n, δᵢ = Sᵢ − avg라 하면, 이미지 i의 각 토큰에서 α·δᵢ / (토큰 수)를 뺀다.
  - 결과: **Sᵢ′ = (1−α)·Sᵢ + α·avg**
  - 행 합은 유지된다. 다시 정규화하거나 음수를 잘라내지 않는다.
- T > base_ratio인 (head, 행)에만 적용한다. 기본값은 α=0.5, base_ratio=0.2다.
- 공식 코드의 특성:
  - 이미지마다 토큰 수가 같다고 가정한다(672px resize).
  - 이미지 구간이 `vision_start`부터 시작해 한 칸 어긋난다.
  - 확률을 bf16으로 수정한다.

## 전체 순서

### 0단계: 로컬 환경 (코드 변경 없음)
- `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt` (`.venv/`는 이미 gitignore 대상)
- 기존 테스트 `python -m pytest -m "not gpu"`가 통과하는지 확인한다. 지금 이 Mac의 python3에는 torch와 transformers가 없다.

### 1단계: 로컬 코드 작성 (승인 필요)
- **`src/dab.py`** (새 파일)
  - `dab_delta(P, spans, alpha, base_ratio)`: 순수 torch 함수(fp32). 이미지별 실제 토큰 수를 쓰고, 토큰 수가 같으면 공식 코드와 같다.
  - `DABIntervention(AttentionIntervention)`: `AttentionIntervention`(src/intervene.py:76)을 상속한다.
    - 레지스트리 등록과 복원, `is_text_attention`, `layer_set`은 재사용한다.
    - 계산 순서:
      1. 기본 출력은 sdpa(fp32 누적)로 계산한다.
      2. query 행 q0:L의 P를 fp32로 직접 계산한다. `attn_probe.repeat_kv`를 재사용하고 `last_row_attention`을 여러 행으로 일반화한다.
      3. 출력[q0:] += Δ·V
    - 이미지 구간은 `vlm.segments(inputs)`로 잡고, q0는 마지막 이미지 바로 뒤다.
  - CLI: `--alpha --base_ratio --layers --verify`. run_eval의 인자, 채점, 저장 코드를 재사용한다. 모델은 `attn_impl="eager"`로 로드한다(`isolated.py:57`과 같음).
  - 출력 열: run_eval의 `COLUMNS` + `alpha, base_ratio, masked_frac`
- **`tests/test_dab.py`** (새 파일, CPU)
  - `dab_delta`: 행 합 유지, Sᵢ′ = (1−α)Sᵢ + α·avg, base_ratio 이하 행은 그대로, α=0이면 Δ=0, 공식을 독립적으로 옮겨 적은 계산과 일치
  - 래퍼(`tiny_qwen`): α=0이면 logits 동일, α>0이면 P′V 직접 계산과 1e-5 안에서 일치, 예외가 나도 레지스트리 복원
- **`src/dab_eval.py`** (새 파일, CPU 분석)
  - 같은 qid로 base / DAB / M2 / M1_min / B(held-out)를 합친다.
  - 모델 × N × {∀, ∃}별 AUC와 CI, 짝지은 bootstrap p. `novelty_eval.boot_auc`, `agg_analysis.auc`를 재사용한다.
  - β 재추정: `agg_analysis.fit_beta`에 `m1_single_*` 증거를 넣는다.
  - 결과는 `results/dab/`에 둔다.
- **`logs/queue_gen.sh`**에 step 2개를 추가한다: `dab`(α=0.5, br=0.2), `dabtune`(α 그리드, `data/s1_train.jsonl`)
- **(결정 대기) 다른 모델 계열 소형 테스트**: Qwen3-VL, InternVL3, LLaVA-OV config로 소형 랜덤 모델을 만들어 이미지 구간과 attention 클래스 판별을 로컬에서 검증한다.
- 완료 기준: `pytest -m "not gpu"` 전부 통과 → git push

### 2단계: Vast 데이터 준비 (기존 스크립트, 코드 변경 없음)
1. `git clone` → `bash setup.sh` (pip, COCO val2017, annotation). `val2017 images: 5000`인지 확인한다.
2. COCO 서버가 막혀 있으면 `bash logs/coco_from_hf.sh`
3. `bash logs/gen_questions.sh`로 문항을 다시 만든다(seed 고정).
4. 다시 만든 `data/questions.jsonl`의 image_ids가 `results/raw/e1_qwen7b.csv`와 3200/3200 일치하는지 확인한다.

### 3단계: Vast 스모크 (전체 실행 전에 반드시)
- **모델 5개 전부**에 `python -m src.dab --limit 5 --verify`를 돌린다.
- 확인 항목:
  - **α=0의 m이 기존 e1 m과 같은지**(차이 ~1e-3 이내)
  - ΔV 경로와 직접 계산의 오차
  - 이미지 몫 표준편차가 (1−α)배로 줄었는지
  - top1 토큰이 Yes/No인지
- `nvidia-smi`로 GPU당 동시 실행 수를 정한다. 참고로 8B는 GPU당 2개까지였다.
- 문항당 시간으로 전체 소요 시간을 추정한다.

### 4단계: Vast 전체 실행
- 주 실행: 모델 5개 × (`questions.jsonl` N=2–8 + `questions_bigN.jsonl` N=12/16)에 α=0.5, br=0.2
- 공정성 튜닝: α ∈ {0.1, 0.25, 0.5, 0.75, 1.0}을 B 학습용 클래스(seed 1)에서 돌려 ∀ AUC 최고값을 고르고, 평가 클래스(seed 0)에 적용한다. 기본값과 튜닝 결과를 모두 보고한다.
- 결과 csv는 바로 git push한다(인스턴스가 사라질 수 있음).

### 5단계: 분석과 기록
- `python -m src.dab_eval`로 예측 P1–P3를 판정한다.
- EXPERIMENTS.md에 "실험 기록 4: DAB 비교" 절을 추가한다.

## 이후 (1단계 결과를 보고 정함)
- MIHBench 외부 검증: `docs/vanilla_baseline.md` (데이터 받기 → 변환 → 바닐라 / DAB / M2 / B)
- B 어댑터 재학습 + HF private 백업. student에 `attn_probe`·`lens`를 돌려 무엇을 배웠는지 분석한다.
- 라벨 검수: 객체 없는 이미지 약 200장을 사람이 확인해 COCO 라벨 오류율을 보고한다.
- (선택) 공식 DAB 교차검증: transformers 4.51.3 별도 venv, 672px 50문항, DAB 적용 전후 m 변화량 상관.
