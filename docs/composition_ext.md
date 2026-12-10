# 실험 D 확장: 7개 모델 × 분할 1·2·3 (설계, 실행 전 기록 2026-12-11 01:04 한국시간)

- 상태: **설계.** 실행 전. 예측을 커밋·push한 뒤 GPU에서 실행한다 (커밋·push는 사용자 승인 뒤).
- 이유: 실험 D(증거 구성비, `evidence_cd.md` 6–8절·13절)는 모델 2개(7B, InternVL3)와 분할 1개로만 했다. 논문 5절의 다른 표(7개 모델, 분할 3개)와 범위를 맞춘다. 사용자 결정 (2026-12-11 "C로 진행해줘": 7개 모델 × 분할 3개 전부).
- 2026-12-05의 "새 GPU 실험 없음" 결정에 대한 두 번째 예외다 (첫 번째는 P190–P191).
- 예측 번호: P192–P196 (P190–P191 다음).
- 기존 문서 `evidence_cd.md`의 예측·기준 절(3–4절, 6–8절)과 분석 코드 `scripts/composition_analysis.py`는 바꾸지 않는다.

## 1. 이 기록 전에 본 것 (예측이 아니다)
- 7B, InternVL3의 분할 1 실험 D 결과 전부 (`evidence_cd.md` 13절). φ 0.12 / 0.08, ρ 1.10 / 1.56, All의 R²(평균) − R²(min) +0.54 / +0.58, ψ 0.65 / 0.65, Any의 R²(max) − R²(평균) +0.29 / +0.33.
- 실험 D의 k=0·1 묶음은 기존 test의 N=8 All 최소 쌍 그대로다. 그래서 7개 모델 × 분할 3개의 k=0·1 All 점수는 이미 안다. 아래 표는 분할 3개를 합친 평균이다 (2026-12-11 계산, 입력: `results/coco2017_custom/raw/vanilla/coco2017_s{S}_e1_test_{tag}.csv`, `m1/coco2017_s{S}_m1_single_test_{tag}.csv`).

| 모델 | 단일 사진 점수: 있음 | 없음 | k=0 All | k=1 All | 첫 단계 낙폭 | 어림 φ |
|---|---|---|---|---|---|---|
| 3B | +2.90 | −4.67 | +1.08 | +0.75 | 0.34 | 0.06 |
| 7B | +5.78 | −9.66 | +0.06 | −1.15 | 1.21 | 0.12 |
| Qwen3-VL | +13.69 | −16.30 | +2.31 | −8.40 | 10.71 | 0.58 |
| InternVL3 | +8.70 | −9.84 | +2.30 | +0.94 | 1.36 | 0.11 |
| LLaVA-OV | +3.72 | −5.03 | +0.05 | −0.43 | 0.47 | 0.09 |
| Idefics3 | +4.24 | −5.99 | −1.20 | −1.56 | 0.36 | 0.07 |
| Gemma 4 | +13.55 | −20.96 | +5.38 | +1.94 | 3.45 | 0.13 |

  - 어림 φ = (k=0 − k=1) / (k=0 − 단일 없음 평균). k=8 점수를 모르므로 단일 사진의 없음 점수 평균으로 대신한 어림값이다.
  - Qwen3-VL만 첫 반례 한 장에서 평균 점수가 크게 떨어진다 (k=1의 중앙값 −10.39).
- 관찰 분석(논문 5.2절 표, 2026-12-10 계산): All의 R²(Mean) − R²(Min)이 6개 모델은 +.124 ~ +.214이고 CI가 0보다 크다. Qwen3-VL은 +.019 [−.007, +.043]로 구분되지 않는다. N=8만 보면 Qwen3-VL도 +.119 [+.046, +.185]다.
- 7B, InternVL3의 분할 1 곡선 (k별 평균 점수, 규칙 예측. 2026-12-11 계산).
- **보지 않은 것**: 5개 모델의 k ≥ 2 All 점수와 모든 k의 Any 점수, 7B·InternVL3의 분할 2·3에서 k ≥ 2 All 점수와 모든 k의 Any 점수.

## 2. 새로 실행하는 것
| 모델 | 분할 1 | 분할 2 | 분할 3 |
|---|---|---|---|
| 7B, InternVL3 | 있음 (2026-12-04, 다시 돌리지 않음) | 새로 | 새로 |
| 3B, Qwen3-VL, LLaVA-OV, Idefics3, Gemma 4 | 새로 | 새로 | 새로 |

새 실행 19개, 실행마다 문항 1,800개 (시퀀스 100개 × k 9단계 × 질문 2개, 모두 N=8).

## 3. 자료와 실행
- 문항 파일: 기존 생성 코드 `scripts/make_composition.py`를 바꾸지 않고 `build 2`, `build 3`으로 만들었다 (2026-12-11 00:55). 모델 출력은 생성에 쓰지 않는다. 분할 1 파일은 그대로다.

| 파일 | sha256 | 시퀀스 | 사진 | 새 없음 사진 후보 최소 |
|---|---|---|---|---|
| `data/composition/composition_s1.jsonl` | `843f73bf64a30d736b339ebddc42ccc0f2d44192d861f9868bf41e6dd402891f` | 100 | 1,317 | 156 |
| `data/composition/composition_s2.jsonl` | `8f96c4feb5503a329f29e5e1f03029a9df2e4c45ff242defa4140d4397c71834` | 100 | 1,350 | 159 |
| `data/composition/composition_s3.jsonl` | `87a304380c6ab94ed914e73ab35e56dd2389397b971a59ff3b9032f9289c9590` | 100 | 1,341 | 157 |

  - `make_composition.py check 2`, `check 3` 통과. 7개 모델 모두 시퀀스의 모든 (클래스, 사진)에 단일 사진 점수가 있다.
- 모델과 snapshot (이전 실행과 같은 값으로 고정):

| 실행 이름 (파일 이름의 tag) | HF id | snapshot |
|---|---|---|
| qwen2.5-vl-3b (qwen3b) | Qwen/Qwen2.5-VL-3B-Instruct | `66285546d2b821cf421d4f5eb2576359d3770cd3` |
| qwen2.5-vl-7b (qwen7b) | Qwen/Qwen2.5-VL-7B-Instruct | `cc594898137f460bfe9f0759e9844b3ce807cfb5` |
| qwen3-vl-8b (qwen3vl8b) | Qwen/Qwen3-VL-8B-Instruct | `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b` |
| internvl3-8b (internvl8b) | OpenGVLab/InternVL3-8B-hf | `259a3b64a14623c0ec91a045cb43f7c5af5fa6af` |
| llava-onevision-7b (llavaov7b) | llava-hf/llava-onevision-qwen2-7b-ov-hf | `0d50680527681998e456c7b78950205bedd8a068` |
| idefics3-8b (idefics3) | HuggingFaceM4/Idefics3-8B-Llama3 | `fddb4ff79181e55a994674777e06cd5456ce3dc3` |
| gemma4-12b (gemma4) | google/gemma-4-12B-it | `43c9d014b231474fa7212dbb48a762566c2b255d` |

- 명령 (2026-12-04와 같다): `python -m src.run_eval --model <실행 이름> --questions data/composition/composition_s{S}.jsonl --out results/evidence_cd/d_raw/comp_s{S}_e1_{tag}.csv`
- 품질 점검 (모델마다 본 실행 전에 한 번): 분할 1의 앞 12개 시퀀스에서 All 질문의 k=0·1 문항 24개를 돌려, 기존 test 점수(`results/coco2017_custom/raw/vanilla/coco2017_s1_e1_test_{tag}.csv`, `base_qid`로 대응)와 비교한다. 기준은 24문항 모두 출력되고 점수 차이의 최댓값이 0.05 미만이다. 실패한 모델은 실행하지 않고 "실행 실패"로 보고한다. 기준은 바꾸지 않는다.
- 실행 뒤 재현 확인: (모델, 분할)마다 k=0·1 All 200문항과 기존 test 점수의 평균 절댓값 차이가 0.02 이하인지 본다 (`evidence_cd.md` 13절과 같은 기준). 미달이어도 빼지 않고 표시한다.
- 서버 디스크 여유가 60GB라 모델 7개를 한꺼번에 둘 수 없다. Qwen3-VL과 3B의 실행이 끝나면 두 모델 파일을 지우고 7B와 InternVL3를 받는다. 결과와는 무관하다.

## 4. 분석
- 코드: `scripts/composition_ext.py`. 기존 `scripts/composition_analysis.py`의 `analyze`를 그대로 부른다. 지표(φ, ρ, ψ), 클래스 단위 5겹의 held-out R², 시퀀스 단위 재추출 2,000회, 난수(`default_rng(0)`, `default_rng(1)`)가 모두 기존과 같다.
  - 확인: 이 코드로 분할 1의 7B·InternVL3를 다시 계산하면 기존 `results/evidence_cd/d_main/summary.csv`와 수치 열 22개가 모두 같다 (최대 차이 2e-16).
- **주 분석**: 모델마다 분할 1·2·3을 합친 시퀀스 300개. **보조**: 분할별 100개.
- 분할끼리 (클래스, 사진)이 일부 겹친다 (약 19%). 교차검증은 클래스 단위 5겹이라 같은 클래스가 학습 겹과 평가 겹에 함께 들지 않는다. 재추출은 기존과 같이 시퀀스 단위다.
- 그림용 곡선: 모델·질문·k별 평균 점수와 95% CI, 평균·min·max 규칙의 held-out 예측 평균을 `curve.csv`로 낸다.
- 명령: `COMPOSITION_EXT_COMMITTED=1 python scripts/composition_ext.py run results/evidence_cd/d_ext` (출력: `report.txt`, `summary_pooled.csv`, `summary_by_split.csv`, `curve.csv`)

## 5. 판정 기준 (`evidence_cd.md` 7·8절 그대로)
- c127: All의 첫 단계 몫 φ ≤ 0.35
- c128: All의 뒤 단계 비 ρ ≥ 0.5
- c129: All에서 held-out R²(평균) − R²(min) ≥ 0.10이고 CI 하한 > 0
- c130: Any의 마지막 단계 몫 ψ ≥ 0.50이고, held-out R²(max) − R²(평균) ≥ 0.10이며 CI 하한 > 0
- All 판정: R²(평균) − R²(min)의 CI 하한 > 0이면 "평균형", CI 상한 < 0이면 "min형", 그 밖은 "구분되지 않음"
- Any 판정: R²(max) − R²(평균)의 CI 하한 > 0이면 "max형"
- 결과를 본 뒤 기준을 바꾸지 않는다. 예측이 틀려도 지우지 않는다.

## 6. 사전 예측
- **P192**: 7B와 InternVL3는 분할 3개를 합친 자료에서 c127–c130을 모두 충족한다. 그리고 분할 2와 분할 3 각각에서 All 판정이 "평균형"이다.
- **P193**: 3B, LLaVA-OV, Idefics3, Gemma 4는 합친 자료에서 c127–c129를 모두 충족한다. 근거: 어림 φ가 0.06–0.13이다.
- **P194**: Qwen3-VL은 합친 자료에서 φ > 0.35이고, φ가 7개 모델 중 가장 크다. 근거: 어림 φ가 0.58이다.
- **P195 (확신 낮음)**: Qwen3-VL의 All 판정은 "평균형"이 아니다 ("min형" 또는 "구분되지 않음"). 근거: 첫 반례에서 크게 떨어진 뒤 남은 낙폭이 작으면 min이 평균만큼 또는 더 잘 맞는다. 반대 근거: N=8의 관찰 분석에서는 평균이 더 잘 맞았다 (+.119).
- **P196**: 7개 모델 모두 Any에서 held-out R²(max) − R²(평균) ≥ 0.10이고 CI 하한 > 0이다. ψ는 모델별로 보고만 한다 (7B·InternVL3의 ψ 기준은 P192의 c130에 들어 있다).

## 7. 결과 사용 규칙
- 논문에는 분할 3개를 합친 값을 쓴다. 7개 모델을 모두 표에 싣는다. 예측이 틀리거나 "평균형"이 아닌 모델이 나와도 빼지 않는다.
- 본문 그림에 싣는 모델은 지금 정한다: 7B, InternVL3, Qwen3-VL. 앞의 둘은 기존 그림의 모델이고, Qwen3-VL은 기존 결과에서 유일하게 다르게 보이는 모델이다. 나머지 4개는 부록에 싣는다. 지면 때문에 줄이더라도 Qwen3-VL은 빼지 않는다.
- Qwen3-VL이 "평균형"이 아니면, 본문에서 평균 같은 집계를 모든 모델의 성질로 쓰지 않고 해당하는 모델 수를 밝혀 쓴다.
- 표현 규칙은 그대로다: "평균 같은 집계"로 쓰고 "평균 규칙을 따른다"고 쓰지 않는다. 범위는 COCO, N=8이다.
- 분할 1의 기존 결과(`evidence_cd.md` 13절, `results/evidence_cd/d_main/`)는 그대로 둔다.

## 8. 서버 실행 절차
- 서버: Vast, RTX 4090 48GB 4장 (P190–P191을 돌리는 그 서버). 극성 실행이 끝난 GPU부터 차례로 쓴다.
- 스크립트: `logs/run/comp_ext/run.sh`(준비·시작), `logs/run/comp_ext/worker.sh`(GPU마다 작업 줄 처리).
  1. 레포를 예측 커밋까지 당겨 오고 예측 커밋이 HEAD에 있는지 확인
  2. 문항 파일 해시 확인 (manifest와 비교), 사진 받기
  3. `pip freeze`, 실행 기록 `results/evidence_cd/run_ext.json`
  4. GPU마다 작업 줄을 차례로 실행. 모델마다 첫 실행 전에 품질 점검(3절)
  5. 실행 시간은 `results/evidence_cd/compute/runs.csv`에 이어 적는다
- 배치 (GPU 4장):

| GPU | 작업 순서 |
|---|---|
| 0 | Gemma 4 분할 1 → 2 |
| 1 | Gemma 4 분할 3 → Idefics3 분할 1 → LLaVA-OV 분할 1 |
| 2 | Idefics3 분할 2 → 3 → LLaVA-OV 분할 2 → 3 |
| 3 | Qwen3-VL 분할 1 → 2 → 3 → 3B 분할 1 → 2 → 3 → (두 모델 삭제, 7B·InternVL3 받기) → 7B 분할 2 → 3 → InternVL3 분할 2 → 3 |

## 9. 결과
(실행 뒤에 적는다.)
