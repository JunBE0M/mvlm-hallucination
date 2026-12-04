# 다음 GPU 세션 계획 (2026-12-04, 확정안 2026-12-04 01:38 한국시간)

- 결정 기록 (2026-12-04, 사용자): 리뷰 대응 실험 3개와 Qwen 계열이 아닌 모델 평가를 다음 GPU 세션에 한다. 이 세션을 마지막 주요 GPU 실험으로 한다. **새 실험 조건은 임의로 늘리지 않는다.**
- 진행 순서: 설계 수정 → 코드 구현 → CPU 테스트 → 변경 사항과 비용 보고. **원격 push, GPU 서버 생성과 실행은 보고 뒤에 따로 승인받는다.** 기존 코드와 실험 결과는 보존한다.
- 범위에 대한 주의: 2026-12-02의 "새 질문을 열지 않는다"보다 범위가 넓어진다. 네 실험 모두 이미 세운 주장(A1–A3)에 대한 대안 설명을 가르거나 범위 한계를 푸는 것이다.
- 지금 서버는 없다 (2026-12-04 00:45 삭제). 새 인스턴스가 필요하다 (RTX 4090 48GB × 4 기준으로 산정).

## 1. 실험 목록과 실행 순서
| 순서 | 실험 | 답하는 질문 | 설계 문서 | 사전 예측 |
|---|---|---|---|---|
| 1 | 7B MIHBench 재실행 (바닐라, b, M2-Mean) | 7B의 MIHBench 결과가 다른 서버 환경이라는 주의를 없앤다 | 아래 1-1 | 없음 (재현 확인) |
| 2 | 극성 2×2 (기존 5개 모델 × seed 3, 7B 학생 2개, 신규 모델 2개) | 실패가 양화사를 따르는가, 결정 증거의 종류를 따르는가 | `polarity_check.md` | P80–P88 |
| 3 | 토큰 수 통제 (주: 해상도 높임, 보조: 낮춤) | 사진 수 때문인가, 시퀀스 길이 때문인가 | `token_control.md` | P89–P93, P103–P105 |
| 4 | Qwen 계열이 아닌 모델 2개 (Idefics3-8B, Gemma 4 12B) | 현상과 진단이 Qwen 계열 밖에서도 나타나는가 | `nonqwen_models.md` | P97–P100 |
| 5 | 단계별 추론 대조 (조건 8개) | 사진마다 판정을 쓰게 하면, 또는 규칙을 알려 주면 해결되는가 | `cot_prompt_control.md` 8·9절 | P24–P28, P94–P96, P101–P102 |

- GPU 4장이면 1–5를 한 세션에 나란히 돌린다. 신규 모델의 극성 2×2는 4번의 점검이 끝난 뒤에 돌린다.
- 넣지 않은 것: 지연·VRAM 단독 측정 (이전 초안의 선택 항목. 이번 확정안에 없으므로 하지 않는다).

### 1-1. 7B MIHBench 재실행
- `bash logs/queue_gen.sh qwen2.5-vl-7b qwen7b mih_e1`, `DSEEDS=1 … mih_eval_both mih_eval_both_m2mean` (3단계, 단계당 약 10분).
- 판정: 2026-12-01 결과와 ∀ AUC 차이가 세 부분집합 모두 .005 이하이면 기존 값을 유지하고 "환경이 다르다"는 주의를 "재실행으로 확인"으로 바꾼다. 넘으면 새 값으로 바꾸고 `results_tables.md` 21절을 고친다 (기존 값은 지우지 않고 함께 적는다).
- 출력은 기존 파일을 덮어쓰지 않도록 새 폴더(`results/mihbench/raw_rerun1204/`)에 둔다.

## 2. 코드: 기존 코드 변경과 신규 구현
| 실험 | 기존 코드 변경 | 신규 구현 |
|---|---|---|
| 극성 2×2 | 없음 | `scripts/make_polarity.py` (문항 생성·점검), `scripts/polarity_analysis.py` |
| 토큰 수 통제 | 없음 (`--config`로 해상도 지정) | 설정 파일 6개 (`configs/tok_k*.yaml`), `scripts/make_token_cells.py` (N별 문항 부분집합), `scripts/token_control_analysis.py`, 테스트 |
| 단계별 추론 | 없음 | `src/cot_eval.py`, `tests/test_cot_eval.py`, `scripts/cot_analysis.py` |
| 신규 모델 2개 | `src/models.py`: 모델 등록 2줄, 계열 연결 몇 줄 | `src/models_ext.py` (새 모델 클래스 2개), 테스트 |
| 실행 기록 | 없음 | `src/run_manifest.py` (`run.json` 작성, 아래 5절), 테스트 |
| 7B MIHBench 재실행 | 없음 | 없음 (출력 폴더만 다르게) |

- 모든 새 코드는 CPU 테스트를 먼저 통과시키고, 서버에서는 기존 test 24문항 재현 확인(점수 차이 0.0000)을 먼저 한다.

## 3. 문항 수, forward 수, 생성 토큰 수, 예상 GPU 비용
| 실험 | 모델 수 | 새 문항 | forward (전체) | 생성 토큰 | GPU시간 |
|---|---|---|---|---|---|
| 7B MIHBench 재실행 | 1 | 없음 | 7,200 | 0 | 약 0.5 |
| 극성 2×2: 5개 모델 (seed 1은 문형 2개, seed 2·3은 주 문형) | 5 | 새 "모두 없음" 짝 400 × seed 3. 나머지는 기존 사진 묶음에 질문만 바꿈 | 66,000 | 0 | 약 8.8 |
| 극성 2×2: 7B 학생 2개 (seed 1, 주 문형) | 2 | 없음 | 7,200 | 0 | 약 0.9 |
| 극성 2×2: 신규 모델 2개 (seed 1, 주 문형) | 2 | 없음 | 7,200 | 0 | 약 0.7–1.6 |
| 토큰 수 통제: 주 실험 | 3 | 없음 (기존 test 문항) | 27,738 | 0 | 약 4 |
| 토큰 수 통제: 보조 실험 | 3 | 없음 | 37,866 | 0 | 약 1.6 |
| 신규 모델 2개: 바닐라와 사진별 분해 (+ Gemma 4 점검) | 2 | 없음 | 약 44,200 | 0 | 약 2.2–6.7 |
| 단계별 추론 (조건 8개) | 5 (생성은 3) | 없음 (기존 test·큰 N 문항) | 약 25,400 | 최대 약 40만 | 약 6.8 |
| **합** | 기존 5 + 신규 2 | | **약 22만** | **최대 약 40만** | **약 26–31** |

- 산정 근거: 실측 실행 시간 (`results/coco2017_custom/compute/runs.csv`). test 1,600문항 평가 1회에 3B 635초, 7B 752초, Qwen3-VL 571초, InternVL3 654초, LLaVA 1,249초.
- 추정이 들어간 곳: 생성 속도(토큰당 0.03초 가정), 해상도를 바꾼 칸의 문항당 시간(토큰 수에 비례한다고 가정), 새 모델의 속도(기존 8B급의 범위로 가정). 서버에서 첫 20문항으로 다시 잰다.
- 벽시계: GPU 4장으로 약 7–8시간 + 준비(사진·모델 받기, 재현 확인) 약 1시간.
- 금액은 GPU시간 × 시간당 단가다 (단가는 인스턴스에 따라 다르다).
- 학습은 없다. VRAM은 기존 평가 수준이다 (최대 약 20GB, 신규 12B급 모델은 약 24GB 이상).

## 4. 사전 예측의 커밋
- 추적 대상: `docs/` 가운데 **사전 예측과 실험 설계 문서만** git으로 추적한다. 논문 초안, 평가서, 결과 정리는 추적하지 않는다. 목록과 예측 번호별 위치는 `docs/PREREGISTRATION.md`.
- P80–P105 (이번 세션)는 실행 전에 커밋하고, 원격 push는 사용자 승인 뒤에 한다. 커밋 해시를 `run.json`에 적는다.
- **P1–P79는 소급 커밋이다.** 이 예측들이 적힌 문서는 2026-12-04에 처음 커밋됐고, 그때는 결과를 이미 본 뒤다. 문서 안의 "실행 전 기록" 시각은 로컬에서 적은 것이며 git으로 증명되지 않는다 (`docs/PREREGISTRATION.md`에 명시).

## 5. 실행 기록 `run.json` (세션마다 하나, `src/run_manifest.py`가 작성)
| 항목 | 내용 |
|---|---|
| `prediction_commit` | 예측 문서를 커밋한 해시와 그 시각 |
| `code_commit` | 실행 코드의 커밋 해시, 작업 폴더에 커밋되지 않은 변경이 있는지와 그 파일 목록 |
| `question_files` | 문항 파일마다 경로, sha256, 문항 수 |
| `models` | 모델마다 Hugging Face 저장소와 snapshot 해시. 학생은 체크포인트 경로와 가중치 파일 sha256 |
| `libraries` | python, torch, torchvision, transformers, peft, accelerate, numpy, pandas 버전 (전체 목록은 `pip freeze` 파일 경로) |
| `gpu` | GPU 이름, 개수, 메모리, 드라이버, CUDA 버전 |
| `seeds` | 데이터 seed, 문항 생성 난수 규칙 |
| `inference` | 정밀도(본체 bf16, 마지막 층 fp32), attention 구현, 해상도 설정(설정 파일별 max·min 픽셀), 답 토큰, 생성 설정(greedy, 최대 토큰 수) |
| `commands` | GPU별 작업 목록 |

- 서버에서 실행 직전에 만들고, 결과와 함께 내려받아 `results/<세션>/run.json`에 둔다.

## 6. 실행 전 체크리스트
1. 사전 예측 문서 커밋 (완료 여부와 해시는 `docs/PREREGISTRATION.md`). 원격 push는 승인 뒤.
2. 문항 파일을 만들고 `check`를 통과시킨 뒤 sha256을 설계 문서에 적는다.
3. 새 코드의 CPU 테스트 통과, 코드 커밋.
4. 신규 모델: 세션 시작 때 단일 사진 질문만으로 사진당 토큰 수와 단일 사진 인식을 확인하고 설정을 고정한다 (다중 사진 결과를 보기 전).
5. 서버: 환경 기록, 기존 test 24문항 재현 확인, `run.json` 작성.
6. 첫 20문항으로 속도를 재고 3절의 비용을 고친다.
7. 실행 뒤: 결과와 로그를 받고 해시를 대조한 다음, 사용자 확인을 받아 서버를 지운다.

## 7. 결정 사항 (2026-12-04 사용자)
| 항목 | 결정 |
|---|---|
| 극성 2×2 규모 | 기본안, seed 3개 |
| 7B 학생 | b와 M2-Mean (seed 1) 포함. M1-Min은 하지 않음 |
| 신규 모델 | Idefics3-8B와 Gemma 4 12B. 기본 평가와 극성 2×2 |
| 토큰 수 통제 | 높이는 방향이 주 실험, 낮추는 방향이 보조 실험. 판정은 주 실험으로 |
| 단계별 추론 | 조건 8개 |
| MIHBench 재실행 | 7B 바닐라, b, M2-Mean |
| 추가 학습 | 없음 |
| 사전 예측 | 실행 전 커밋. push와 GPU 실행은 보고 뒤 승인 |

## 8. 구현 상태와 실행 명령 (2026-12-04 02:02 한국시간. CPU 테스트까지 끝, GPU 실행 전)
- 새 코드는 모두 작성했고 CPU 테스트를 통과했다 (전체 163개 통과, 1개 건너뜀. 새 테스트 23개). 기존 코드에서 바꾼 것은 `src/models.py`의 모델 등록과 불러오기 분기 10줄뿐이다.
- 문항 파일: 극성 2×2는 seed 3개 모두 생성·점검 통과 (`polarity_check.md` 7절에 sha256). 토큰 수 통제와 단계별 추론은 기존 test 문항을 쓴다.
- 실행 전에 남은 것: 코드 커밋, 원격 push, 서버 생성 (모두 사용자 승인 뒤). 서버용 작업 목록 스크립트는 승인 뒤에 아래 명령으로 만든다.

실행 명령 (서버의 레포 루트에서. `R="python -m src.track"`, 모델 이름과 태그는 `scripts/README.md`)

| 실험 | 명령 |
|---|---|
| 7B MIHBench 재실행 | `bash logs/queue_gen.sh qwen2.5-vl-7b qwen7b mih_e1`, `DSEEDS=1 bash logs/queue_gen.sh qwen2.5-vl-7b qwen7b mih_eval_both mih_eval_both_m2mean` (출력 폴더는 `results/mihbench/raw_rerun1204/`로 옮겨 기존 파일을 덮어쓰지 않는다) |
| 극성 2×2 | `$R src.run_eval --model <모델> --questions data/polarity/polarity_s<S>_<main\|aux>.jsonl --out results/polarity/raw/pol_s<S>_<main\|aux>_e1_<tag>.csv`. 학생은 `--adapter ckpt/coco2017_s1_B_qwen7b_<both\|both_m2mean>/epoch1 --out …/pol_s1_main_B_qwen7b_<이름>.csv` |
| 토큰 수 통제 | 칸마다 `$R src.run_eval --config configs/tok_<k>.yaml --model <모델> --questions data/tokctl/test_s<S>_N<n>.jsonl --out results/tokctl/raw/tok_s<S>_N<n>_<k>_e1_<tag>.csv`, 단일 사진은 `$R src.per_image --config configs/tok_<k>.yaml --model <모델> --questions data/tokctl/test_s1_N<n>.jsonl --out results/tokctl/raw/tok_s1_N<n>_<k>_m1_<tag>.csv` (칸 목록 `data/tokctl/cells.json`) |
| 신규 모델 | `DSEEDS='1 2 3' SPLITS=test bash logs/queue_gen.sh <idefics3-8b\|gemma4-12b> <tag> coco_e1 coco_m1`, 극성 2×2는 위와 같은 명령, Gemma 4 점검은 `--model gemma4-12b-t140` |
| 단계별 추론 | `$R src.cot_eval --model <모델> --cond <R\|Z\|S\|SR\|SL\|O\|F> --questions data/splits/coco2017_seed1/<test\|test_extN>.jsonl --out results/cot/raw/cot_s1_<split>_<조건>_<tag>.csv` (Z와 F는 `--qtypes forall_yes forall_no`) |
| 실행 기록 | `python -m src.run_manifest --out results/session1204/run.json --session session1204 --pred_commit 8e54060 --questions … --models … --adapters … --configs …` (커밋되지 않은 코드가 있으면 거부한다) |

분석 (로컬, CPU): `python scripts/polarity_analysis.py`, `python scripts/token_control_analysis.py`, `python scripts/cot_analysis.py`. 신규 모델의 기본 분석은 기존 스크립트(`src.dab_eval`, `scripts/mean_check.py`)에 태그를 넣어 돌린다.

## 9. 실행 기록 (2026-12-04)
- 서버: Vast.ai 인스턴스 63923994, RTX 4090 48GB × 8, torch 2.14.1+cu132, transformers 5.22.2, peft 0.22.0. 준비 02:17–02:36, 점검 02:37–02:42, 본 실행 **02:43–08:17** (한국시간).
- 점검: 기존 5개 모델의 seed 1 test 앞 24문항이 기존 결과와 점수 차이 0.0000. 신규 모델 2개는 단일 사진 질문 20개로 점검 통과 (`nonqwen_models.md` 9절).
- 실행 기록: `results/session1204/run.json` (예측 커밋 `8e54060`, 코드 커밋 `d9a3e3a`, 커밋되지 않은 코드 없음, 문항 파일 21개의 sha256, 모델 8개의 snapshot, 체크포인트 2개의 sha256, 작업 145개).
- 결과: 작업 145개 모두 종료 코드 0, 문항 단위 오류 0. 서버의 결과·로그·데이터 파일 817개를 로컬과 sha256으로 전수 대조해 모두 일치. **인스턴스 삭제 08:22** (사용자 지시), 접속 거부 확인.

실제 사용량 (실행 기록 `results/*/compute/runs*.csv`)
| 실험 | 실행 수 | GPU시간 (예상) | VRAM 최대 |
|---|---|---|---|
| 7B MIHBench 재실행 | 3 | 0.53 (0.5) | 18.2GB |
| 극성 2×2 | 24 | 16.70 (10.4–11.3) | 27.0GB |
| 토큰 수 통제 | 96 | 5.63 (5.6) | 19.5GB |
| 신규 모델 (바닐라, 사진별 분해, 점검) | 19 | 2.74 (2.2–6.7) | 27.0GB |
| 단계별 추론 | 18 | 8.58 (6.8) | 21.2GB |
| **합** | 160 | **34.2** (26–31) | |

- 예상보다 오래 걸린 곳은 극성 2×2와 단계별 추론이다. 벽시계는 5시간 34분으로, 예상(3.5–4.5시간)보다 길었다.

### 9-1. 7B MIHBench 재실행의 판정 (1-1절의 기준)
| 방법 | official | label_consistent | single_cx | 점수 차이 평균 (최대) | 판정 일치 |
|---|---|---|---|---|---|
| 바닐라 | .890 → .890 | .953 → .953 | .824 → .823 | 0.042 (0.266) | 99.7% |
| b | .908 → .908 | .973 → .973 | .903 → .903 | 0.024 (0.145) | 99.5% |
| M2-Mean 학생 | .898 → .898 | .960 → .960 | .853 → .853 | 0.035 (0.183) | 99.7% |

- ∀ AUC (2026-12-01 → 재실행). 차이의 최댓값은 .0008로 기준(.005) 안이다. **기존 값을 유지하고**, "7B의 MIHBench 바닐라는 다른 서버 환경 결과"라는 주의를 "같은 환경에서 재실행해 AUC가 .001 안에서 같음을 확인"으로 바꾼다. 재실행 결과는 `results/mihbench/raw_rerun1204/`.

### 9-2. 결과가 있는 곳
| 실험 | 판정 요약 | 문서 |
|---|---|---|
| 극성 2×2 | H-E 채택 (4/5 모델). P83·P88 틀림 | `polarity_check.md` 8절 |
| 토큰 수 통제 | 3개 모델 모두 H-N. 예측 8개 모두 맞음 | `token_control.md` 9절 |
| 신규 모델 2개 | 두 모델 모두 H-general. 예측 4개 모두 맞음 | `nonqwen_models.md` 9절 |
| 단계별 추론 | 예측 10개 중 4개 맞음. 판정을 쓰게 해도, 정답 판정을 써 넣어도 사진 4장 이상에서는 "모두"를 합치지 못함. 규칙을 함께 명시하면 합치는 단계는 고쳐짐 | `cot_prompt_control.md` 11절 |


### 9-3. 같은 날의 사후 확인 (2026-12-04 낮, 새 GPU 실행 없음)
받아 둔 결과 파일을 다시 집계해 확인했다. 사전 예측의 판정은 하나도 바뀌지 않았다.

| 확인 | 결과 | 문서 · 스크립트 |
|---|---|---|
| 단계별 추론의 형식 실패, 토큰 상한, 조건별 분모 | 형식 실패는 모두 생성 상한에 닿은 응답이다. S·SR에서는 ∃에서만 생긴다 (∀ 1/800, 0/800). 일반 단계별 추론의 정확도 82.9%는 답까지 쓴 240문항(대부분 N=2)의 값이다. 처음 적은 집계 일치율·판정 적중은 ∀와 ∃를 합친 값이어서 ∀ 값을 함께 적었다 (P25의 해당 값은 61.2%) | `cot_prompt_control.md` 12-1 – 12-2, 12-6절 · `scripts/cot_checks.py` |
| 외부 집계 (모델이 쓴 판정 줄에 AND·OR를 모델 밖에서 적용) | 7B의 ∀ 정확도 60.7% → 79.4% (+18.7%p [+14.6, +23.0]). 규칙을 명시한 조건은 외부 AND와 +1.1%p 차이 | `cot_prompt_control.md` 12-3절 |
| 반사실 주입 F의 방향별 정리 | 글을 따른 비율 67.2%는 99.2%(글이 Yes를 뜻함)와 35.2%(글이 No를 뜻함)의 평균이다. 점수는 글을 따른다 (글 기준 AUC .917) | `cot_prompt_control.md` 12-4절 |
| 줄의 위치 (사후 관찰) | 사진 4장 이상에서 Absent 한 줄이 마지막 줄이 아니면 No로 답하는 일이 사실상 없다 (O에서 세 모델 합쳐 1/768) | `cot_prompt_control.md` 12-5절 |
| 토큰 수 회귀의 신뢰구간 | 보고한 구간은 그대로 재현된다. 쌍을 뽑는 변동만 담는 구간이라, 칸 평균 8개의 OLS 구간 등을 함께 적었다. 사진 수의 계수는 어느 방식으로도 0에서 멀고, 총 토큰 수의 계수는 부호에 의미를 두지 않는다 | `token_control.md` 10절 · `scripts/token_reg_check.py` |
| 전체 결과와 사전 예측 통합 | P1–P105의 판정 통합표와 12-04 결과를 더한 통합 문서 | `docs/results_all_1204.md` (추적하지 않는 문서) |
